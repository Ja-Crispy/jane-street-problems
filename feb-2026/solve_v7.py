"""
solve_v7.py -- Aggressive iterated perturbation search.

Key insight from v5 Phase 3 Trial 3: perturbing 6 blocks simultaneously
jumped MSE from 0.304 to 0.272. This shows we need LARGE coordinated changes
that 2-opt can never find.

Strategy:
1. Many perturbation trials (200+) with varied sizes (4-24 blocks)
2. Multiple perturbation TYPES: out-only, inp-only, full-block, mixed
3. Targeted: preferentially perturb high-ratio blocks
4. Iterated: when new best found, restart counter from new best
5. Interleave with Sinkhorn for global refinement
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import json
import time
import random
import hashlib
import os
import numpy as np

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    validate_perm
)
from order import combined_2opt_sweep, insertion_sweep


def polish(evaluator, perm, verbose=False):
    """Combined 2-opt + insertions until convergence."""
    mse = evaluator.full_pass(perm)
    for _ in range(50):
        perm, n_imp, mse = combined_2opt_sweep(evaluator, perm)
        if n_imp == 0:
            break
        if mse < 1e-10:
            return perm, mse
    for _ in range(20):
        perm, n_imp, mse = insertion_sweep(evaluator, perm)
        if n_imp == 0:
            break
        if mse < 1e-10:
            return perm, mse
    for _ in range(10):
        perm, n1, mse = combined_2opt_sweep(evaluator, perm)
        perm, n2, mse = insertion_sweep(evaluator, perm)
        if n1 == 0 and n2 == 0:
            break
        if mse < 1e-10:
            return perm, mse
    return perm, mse


def get_high_ratio_blocks(X, y_pred, perm, pieces, threshold=0.3):
    """Get block positions with high delta/x ratio (likely misplaced)."""
    _, diag = diagnostic_pass(X, y_pred, perm, pieces)
    ratios = [(d['block'], d['ratio']) for d in diag]
    ratios.sort(key=lambda x: x[1], reverse=True)
    high = [b for b, r in ratios if r > threshold]
    return high, ratios


def perturb_out(perm, positions):
    """Shuffle out-pieces among given block positions."""
    new = list(perm)
    out_pieces = [perm[p * 2 + 1] for p in positions]
    random.shuffle(out_pieces)
    for i, p in enumerate(positions):
        new[p * 2 + 1] = out_pieces[i]
    return new


def perturb_inp(perm, positions):
    """Shuffle inp-pieces among given block positions."""
    new = list(perm)
    inp_pieces = [perm[p * 2] for p in positions]
    random.shuffle(inp_pieces)
    for i, p in enumerate(positions):
        new[p * 2] = inp_pieces[i]
    return new


def perturb_blocks(perm, positions):
    """Shuffle entire blocks (inp+out together) among positions."""
    new = list(perm)
    blocks = [(perm[p * 2], perm[p * 2 + 1]) for p in positions]
    random.shuffle(blocks)
    for i, p in enumerate(positions):
        new[p * 2] = blocks[i][0]
        new[p * 2 + 1] = blocks[i][1]
    return new


def perturb_mixed(perm, positions):
    """Shuffle inp and out independently among positions."""
    new = list(perm)
    inp_pieces = [perm[p * 2] for p in positions]
    out_pieces = [perm[p * 2 + 1] for p in positions]
    random.shuffle(inp_pieces)
    random.shuffle(out_pieces)
    for i, p in enumerate(positions):
        new[p * 2] = inp_pieces[i]
        new[p * 2 + 1] = out_pieces[i]
    return new


# Sinkhorn utilities for Phase 2
def sinkhorn(log_alpha, n_iters=20, temp=1.0):
    M = log_alpha / temp
    for _ in range(n_iters):
        M = M - torch.logsumexp(M, dim=1, keepdim=True)
        M = M - torch.logsumexp(M, dim=0, keepdim=True)
    return M.exp()


def hungarian_project(P):
    cost = -P.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    P_hard = torch.zeros_like(P)
    P_hard[row_ind, col_ind] = 1.0
    return P_hard


class JointModel(torch.nn.Module):
    def __init__(self, pieces, inp_indices, out_indices, final_idx, device):
        super().__init__()
        self.device = device
        self.inp_indices = inp_indices
        self.out_indices = out_indices
        self.final_idx = final_idx
        self.inp_W = torch.stack([pieces[i]['weight'] for i in inp_indices]).to(device)
        self.inp_B = torch.stack([pieces[i]['bias'] for i in inp_indices]).to(device)
        self.out_W = torch.stack([pieces[i]['weight'] for i in out_indices]).to(device)
        self.out_B = torch.stack([pieces[i]['bias'] for i in out_indices]).to(device)
        self.final_W = pieces[final_idx]['weight'].to(device)
        self.final_B = pieces[final_idx]['bias'].to(device)
        self.log_alpha_order = torch.nn.Parameter(torch.zeros(48, 48, device=device))
        self.log_alpha_pair = torch.nn.Parameter(torch.zeros(48, 48, device=device))

    def forward(self, X, temp=1.0, n_sinkhorn=20):
        P_order = sinkhorn(self.log_alpha_order, n_iters=n_sinkhorn, temp=temp)
        P_pair = sinkhorn(self.log_alpha_pair, n_iters=n_sinkhorn, temp=temp)
        soft_inp_W = torch.einsum('bi,ido->bdo', P_order, self.inp_W)
        soft_inp_B = torch.einsum('bi,id->bd', P_order, self.inp_B)
        soft_out_W = torch.einsum('bj,jdo->bdo', P_pair, self.out_W)
        soft_out_B = torch.einsum('bj,jd->bd', P_pair, self.out_B)
        x = X
        for k in range(48):
            h = F.relu(F.linear(x, soft_inp_W[k], soft_inp_B[k]))
            delta = F.linear(h, soft_out_W[k], soft_out_B[k])
            x = x + delta
        return F.linear(x, self.final_W, self.final_B).squeeze(-1)

    def get_hard_perm(self, temp=0.01, n_sinkhorn=50):
        with torch.no_grad():
            P_order = sinkhorn(self.log_alpha_order, n_iters=n_sinkhorn, temp=temp)
            P_pair = sinkhorn(self.log_alpha_pair, n_iters=n_sinkhorn, temp=temp)
            order_map = hungarian_project(P_order).argmax(dim=1).tolist()
            pair_map = hungarian_project(P_pair).argmax(dim=1).tolist()
            perm = []
            for k in range(48):
                perm.append(self.inp_indices[order_map[k]])
                perm.append(self.out_indices[pair_map[k]])
            perm.append(self.final_idx)
        return perm

    def init_from_perm(self, perm, strength=3.0):
        inp_to_seq = {idx: seq for seq, idx in enumerate(self.inp_indices)}
        out_to_seq = {idx: seq for seq, idx in enumerate(self.out_indices)}
        with torch.no_grad():
            self.log_alpha_order.zero_()
            self.log_alpha_pair.zero_()
            for k in range(48):
                self.log_alpha_order[k, inp_to_seq[perm[k * 2]]] = strength
                self.log_alpha_pair[k, out_to_seq[perm[k * 2 + 1]]] = strength


def sinkhorn_run(model, X, y_pred, pieces, n_epochs=2000, lr=0.1,
                 n_sinkhorn=25, temp_schedule=None):
    """Single Sinkhorn training run. Returns (best_perm, best_mse)."""
    if temp_schedule is None:
        temp_schedule = [
            (0.0, 2.0), (0.1, 1.0), (0.2, 0.5), (0.3, 0.2),
            (0.4, 0.15), (0.5, 0.1), (0.7, 0.07), (0.85, 0.05), (0.95, 0.03),
        ]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, n_epochs, eta_min=lr / 50
    )
    best_hard_mse = float('inf')
    best_perm = None
    for epoch in range(n_epochs):
        frac = epoch / max(n_epochs - 1, 1)
        temp = temp_schedule[0][1]
        for f, t in temp_schedule:
            if frac >= f:
                temp = t
        pred = model(X, temp=temp, n_sinkhorn=n_sinkhorn)
        loss = ((pred - y_pred) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        should_eval = (epoch + 1) % 100 == 0
        if temp <= 0.15 and (epoch + 1) % 25 == 0:
            should_eval = True
        if epoch == n_epochs - 1:
            should_eval = True
        if should_eval:
            for eval_temp in sorted(set([temp, max(temp, 0.05), 0.01])):
                hard_perm = model.get_hard_perm(temp=eval_temp, n_sinkhorn=80)
                hard_mse = compute_mse(X, y_pred, hard_perm, pieces)
                if hard_mse < best_hard_mse:
                    best_hard_mse = hard_mse
                    best_perm = list(hard_perm)
            if best_hard_mse < 1e-10:
                break
    return best_perm, best_hard_mse


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)

    evaluator = CachedEvaluator(X, y_pred, pieces, device)

    # Load best known result
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path) as f:
        best_perm = json.load(f)['permutation']
    best_mse = evaluator.full_pass(best_perm)
    print(f"Starting MSE: {best_mse:.6f}")

    overall_best_perm = list(best_perm)
    overall_best_mse = best_mse

    # Get diagnostic info for targeted perturbation
    high_ratio, all_ratios = get_high_ratio_blocks(X, y_pred, best_perm, pieces)
    print(f"High-ratio blocks (>{0.3}): {high_ratio}")
    print(f"Top 10 by ratio: {[(b, f'{r:.3f}') for b, r in all_ratios[:10]]}")

    perturb_fns = [
        ("out", perturb_out),
        ("inp", perturb_inp),
        ("block", perturb_blocks),
        ("mixed", perturb_mixed),
    ]

    # =================================================================
    # Phase 1: Massive perturbation search
    # =================================================================
    total_trials = 300
    stale_limit = 80  # restart if no improvement for this many trials
    print(f"\n{'='*60}")
    print(f"=== Phase 1: Iterated perturbation ({total_trials} max trials) ===")
    print(f"{'='*60}\n")

    random.seed(42)
    trial = 0
    stale_count = 0
    round_num = 1

    while trial < total_trials and overall_best_mse > 1e-10:
        # Choose perturbation size: bias toward 4-12 but allow up to 24
        if random.random() < 0.7:
            n_blocks = random.randint(4, 12)
        elif random.random() < 0.5:
            n_blocks = random.randint(12, 20)
        else:
            n_blocks = random.randint(20, 30)
        n_blocks = min(n_blocks, 48)

        # Choose perturbation type
        ptype_name, ptype_fn = random.choice(perturb_fns)

        # Choose positions: mix of random and targeted
        if high_ratio and random.random() < 0.4 and len(high_ratio) >= 3:
            # Targeted: include some high-ratio blocks
            n_targeted = min(len(high_ratio), n_blocks // 2)
            targeted = random.sample(high_ratio, n_targeted)
            remaining = [b for b in range(48) if b not in targeted]
            random_picks = random.sample(remaining, min(n_blocks - n_targeted, len(remaining)))
            positions = targeted + random_picks
        else:
            positions = random.sample(range(48), n_blocks)

        # Perturb
        perm = ptype_fn(overall_best_perm, positions)
        mse_perturbed = evaluator.full_pass(perm)

        # Polish
        perm, mse = polish(evaluator, perm, verbose=False)

        trial += 1
        stale_count += 1

        if mse < overall_best_mse:
            improvement = overall_best_mse - mse
            overall_best_mse = mse
            overall_best_perm = list(perm)
            stale_count = 0

            # Update diagnostic info
            high_ratio, all_ratios = get_high_ratio_blocks(
                X, y_pred, overall_best_perm, pieces
            )

            print(f"  Trial {trial:3d}: {ptype_name:5s} {n_blocks:2d}b "
                  f"{mse_perturbed:.4f} -> {mse:.6f} "
                  f"(imp={improvement:.6f}) ** NEW BEST")

            # Save intermediate result
            result = {
                'mse': overall_best_mse,
                'permutation': list(overall_best_perm),
                'solved': overall_best_mse < 1e-10,
            }
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2)
        else:
            if trial % 20 == 0:
                print(f"  Trial {trial:3d}: no improvement in last {stale_count} trials "
                      f"(best={overall_best_mse:.6f})")

        if stale_count >= stale_limit:
            print(f"\n  Stale for {stale_limit} trials. Moving to Phase 2.\n")
            break

    # =================================================================
    # Phase 2: Sinkhorn exploration from current best
    # =================================================================
    if overall_best_mse > 1e-10:
        n_sinkhorn_runs = 10
        print(f"\n{'='*60}")
        print(f"=== Phase 2: Sinkhorn exploration ({n_sinkhorn_runs} runs) ===")
        print(f"{'='*60}\n")

        for run in range(n_sinkhorn_runs):
            if overall_best_mse < 1e-10:
                break

            torch.manual_seed(run * 137 + 99)
            random.seed(run * 137 + 99)

            strength = random.choice([1.0, 1.5, 2.0, 2.5, 3.0])
            noise_std = random.choice([0.2, 0.3, 0.4, 0.5, 0.7])
            lr = random.choice([0.05, 0.08, 0.10, 0.12, 0.15])
            n_epochs = random.choice([1500, 2000, 2500])
            n_sink = random.choice([20, 25, 30])

            # Choose schedule
            schedules = [
                [(0.0, 2.0), (0.1, 1.0), (0.2, 0.5), (0.3, 0.2),
                 (0.4, 0.15), (0.5, 0.1), (0.7, 0.07), (0.85, 0.05), (0.95, 0.03)],
                [(0.0, 1.5), (0.05, 0.5), (0.15, 0.2), (0.25, 0.15),
                 (0.35, 0.1), (0.6, 0.07), (0.8, 0.05), (0.95, 0.03)],
                [(0.0, 3.0), (0.1, 1.5), (0.2, 0.5), (0.3, 0.2),
                 (0.4, 0.1), (0.75, 0.07), (0.9, 0.05)],
                [(0.0, 5.0), (0.05, 2.0), (0.1, 1.0), (0.15, 0.5),
                 (0.2, 0.2), (0.3, 0.1), (0.6, 0.07), (0.8, 0.05)],
            ]
            sched = schedules[run % len(schedules)]

            # 50% warm from best, 30% warm with heavy noise, 20% cold
            r = random.random()
            if r < 0.5:
                init_type = "warm"
            elif r < 0.8:
                init_type = "noisy"
                noise_std = random.choice([0.5, 0.7, 1.0])
            else:
                init_type = "cold"

            model = JointModel(pieces, inp_indices, out_indices, final_idx, device)

            if init_type in ("warm", "noisy"):
                model.init_from_perm(overall_best_perm, strength=strength)
                with torch.no_grad():
                    model.log_alpha_order.add_(
                        torch.randn_like(model.log_alpha_order) * noise_std
                    )
                    model.log_alpha_pair.add_(
                        torch.randn_like(model.log_alpha_pair) * noise_std
                    )
            else:
                with torch.no_grad():
                    model.log_alpha_order.normal_(0, 0.3)
                    model.log_alpha_pair.normal_(0, 0.3)

            label = (f"Run {run+1:2d}: {init_type}(s={strength},n={noise_std:.1f}) "
                     f"lr={lr} ep={n_epochs}")
            print(f"  {label}", end=" ", flush=True)

            t0 = time.time()
            perm, sink_mse = sinkhorn_run(
                model, X, y_pred, pieces,
                n_epochs=n_epochs, lr=lr, n_sinkhorn=n_sink,
                temp_schedule=sched
            )
            print(f"sink={sink_mse:.4f}", end=" ", flush=True)

            # Polish
            perm, polished_mse = polish(evaluator, perm)
            elapsed = time.time() - t0

            if polished_mse < overall_best_mse:
                overall_best_mse = polished_mse
                overall_best_perm = list(perm)
                print(f"-> {polished_mse:.6f} ({elapsed:.0f}s) ** NEW BEST")

                # Save
                result = {
                    'mse': overall_best_mse,
                    'permutation': list(overall_best_perm),
                    'solved': overall_best_mse < 1e-10,
                }
                with open(result_path, 'w') as f:
                    json.dump(result, f, indent=2)
            else:
                print(f"-> {polished_mse:.6f} ({elapsed:.0f}s)")

    # =================================================================
    # Phase 3: More perturbation from potentially new basin
    # =================================================================
    if overall_best_mse > 1e-10:
        more_trials = 200
        print(f"\n{'='*60}")
        print(f"=== Phase 3: More perturbation ({more_trials} trials) ===")
        print(f"{'='*60}\n")

        # Refresh diagnostics
        high_ratio, all_ratios = get_high_ratio_blocks(
            X, y_pred, overall_best_perm, pieces
        )

        stale_count = 0
        for trial_num in range(more_trials):
            if overall_best_mse < 1e-10:
                break
            if stale_count >= 100:
                print(f"  Stale for 100 trials in Phase 3. Done.")
                break

            n_blocks = random.randint(4, 16)
            ptype_name, ptype_fn = random.choice(perturb_fns)

            if high_ratio and random.random() < 0.4 and len(high_ratio) >= 3:
                n_targeted = min(len(high_ratio), n_blocks // 2)
                targeted = random.sample(high_ratio, n_targeted)
                remaining = [b for b in range(48) if b not in targeted]
                random_picks = random.sample(remaining, min(n_blocks - n_targeted, len(remaining)))
                positions = targeted + random_picks
            else:
                positions = random.sample(range(48), n_blocks)

            perm = ptype_fn(overall_best_perm, positions)
            perm, mse = polish(evaluator, perm, verbose=False)

            stale_count += 1

            if mse < overall_best_mse:
                improvement = overall_best_mse - mse
                overall_best_mse = mse
                overall_best_perm = list(perm)
                stale_count = 0

                high_ratio, all_ratios = get_high_ratio_blocks(
                    X, y_pred, overall_best_perm, pieces
                )

                print(f"  Trial {trial_num+1:3d}: {ptype_name:5s} {n_blocks:2d}b "
                      f"-> {mse:.6f} (imp={improvement:.6f}) ** NEW BEST")

                result = {
                    'mse': overall_best_mse,
                    'permutation': list(overall_best_perm),
                    'solved': overall_best_mse < 1e-10,
                }
                with open(result_path, 'w') as f:
                    json.dump(result, f, indent=2)
            else:
                if (trial_num + 1) % 20 == 0:
                    print(f"  Trial {trial_num+1:3d}: no improvement in last {stale_count} "
                          f"(best={overall_best_mse:.6f})")

    # =================================================================
    # Final result
    # =================================================================
    print(f"\n{'='*60}")
    print(f"=== Final Result ===")
    print(f"{'='*60}")
    print(f"Best MSE: {overall_best_mse:.10f}")

    if overall_best_perm:
        valid, msg = validate_perm(overall_best_perm, inp_indices, out_indices, final_idx)
        print(f"Valid: {valid} ({msg})")

        if overall_best_mse < 1e-10:
            perm_str = ','.join(str(x) for x in overall_best_perm)
            print(f"\nSOLVED!")
            print(f"Permutation: {perm_str}")
            h = hashlib.sha256(perm_str.encode()).hexdigest()
            expected = "093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4"
            print(f"Hash: {h}")
            print(f"Expected: {expected}")
            print(f"Match: {'YES!' if h == expected else 'NO'}")
        else:
            print(f"\nNot solved. Diagnostics:")
            _, diag = diagnostic_pass(X, y_pred, overall_best_perm, pieces)
            for d in diag:
                flag = " <<<" if d['ratio'] > 0.5 else ""
                print(f"  Block {d['block']:2d}: inp={d['inp_piece']:2d} "
                      f"out={d['out_piece']:2d} ratio={d['ratio']:.4f}{flag}")

    # Save final
    result = {
        'mse': overall_best_mse,
        'permutation': list(overall_best_perm) if overall_best_perm else [],
        'solved': overall_best_mse < 1e-10,
    }
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == '__main__':
    main()
