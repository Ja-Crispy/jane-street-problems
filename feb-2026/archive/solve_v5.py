"""
solve_v5.py -- Multi-strategy solver combining:

Phase 1: Exhaustive cost matrix + Hungarian re-pairing
  - For each of 48 positions, try all 48 possible out pieces (others unchanged)
  - Build 48x48 cost matrix, run Hungarian for optimal assignment
  - Can find multi-swap improvements (3-cycles etc.) that 2-opt misses
  - Fast: ~17s per iteration

Phase 2: Improved joint Sinkhorn (warm start from best known result)
  - 3000 epochs with heavy focus on temp=0.05-0.15 (where v4 Run 3 found its best)
  - More Sinkhorn iterations (30-40) for sharper soft matrices
  - Multi-temperature hard MSE evaluation
  - Multiple runs with perturbations

Phase 3: Random perturbation + re-polish
  - Explore neighboring basins by random k-way out-piece rotations
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import numpy as np
import json
import time
import random
import hashlib
import os

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    validate_perm, swap_pairing
)
from order import combined_2opt_sweep, insertion_sweep


# =====================================================================
# Phase 1: Cost matrix + Hungarian re-pairing
# =====================================================================

def build_cost_matrix(evaluator, perm, out_indices, verbose=True):
    """
    Build 48x48 cost matrix for Hungarian re-pairing.

    C[k][j] = MSE when position k uses out_indices[j], everything else unchanged.
    Uses CachedEvaluator for fast incremental evaluation.

    Note: this creates "duplicate" out pieces in the trial perm (position k and
    whatever position currently has out_indices[j] both use it). The MSE still
    captures how well out_indices[j] works at position k given the current
    network state. Hungarian ensures the final assignment is a valid permutation.
    """
    n = 48
    C = np.zeros((n, n))

    # Ensure cache is populated
    evaluator.full_pass(perm)

    t0 = time.time()
    for k in range(n):
        for j in range(n):
            trial_perm = list(perm)
            trial_perm[k * 2 + 1] = out_indices[j]
            C[k, j] = evaluator.trial_pass(trial_perm, from_block=k)

    elapsed = time.time() - t0
    if verbose:
        print(f"  Cost matrix built in {elapsed:.1f}s")

    return C


def hungarian_repairing(evaluator, perm, out_indices, verbose=True):
    """
    One round of cost matrix + Hungarian re-pairing.
    Returns (new_perm, n_changes, new_mse).
    """
    C = build_cost_matrix(evaluator, perm, out_indices, verbose=verbose)

    # Hungarian: minimize total cost
    row_ind, col_ind = linear_sum_assignment(C)

    # Build new perm with Hungarian assignment
    new_perm = list(perm)
    n_changes = 0
    for k in range(48):
        new_out = out_indices[col_ind[k]]
        if new_out != perm[k * 2 + 1]:
            n_changes += 1
        new_perm[k * 2 + 1] = new_out

    new_mse = evaluator.full_pass(new_perm)

    if verbose:
        print(f"  Hungarian: {n_changes} out pieces changed, MSE={new_mse:.6f}")

    return new_perm, n_changes, new_mse


# =====================================================================
# Polish utility
# =====================================================================

def polish(evaluator, perm, verbose=True):
    """Combined 2-opt + insertions until convergence."""
    mse = evaluator.full_pass(perm)
    if verbose:
        print(f"  Polish start: MSE={mse:.6f}")

    for rnd in range(50):
        t0 = time.time()
        perm, n_imp, mse = combined_2opt_sweep(evaluator, perm)
        if verbose:
            print(f"  2-opt {rnd+1:2d}: MSE={mse:.6f} imp={n_imp} ({time.time()-t0:.0f}s)")
        if n_imp == 0:
            break
        if mse < 1e-10:
            return perm, mse

    for rnd in range(20):
        t0 = time.time()
        perm, n_imp, mse = insertion_sweep(evaluator, perm)
        if verbose:
            print(f"  Insert {rnd+1:2d}: MSE={mse:.6f} imp={n_imp} ({time.time()-t0:.0f}s)")
        if n_imp == 0:
            break
        if mse < 1e-10:
            return perm, mse

    for cyc in range(10):
        perm, n1, mse = combined_2opt_sweep(evaluator, perm)
        perm, n2, mse = insertion_sweep(evaluator, perm)
        if verbose:
            print(f"  Cycle {cyc+1}: MSE={mse:.6f} 2opt={n1} ins={n2}")
        if n1 == 0 and n2 == 0:
            break
        if mse < 1e-10:
            return perm, mse

    return perm, mse


# =====================================================================
# Phase 2: Improved joint Sinkhorn
# =====================================================================

def sinkhorn(log_alpha, n_iters=20, temp=1.0):
    """Sinkhorn normalization: convert log_alpha to doubly-stochastic matrix."""
    M = log_alpha / temp
    for _ in range(n_iters):
        M = M - torch.logsumexp(M, dim=1, keepdim=True)
        M = M - torch.logsumexp(M, dim=0, keepdim=True)
    return M.exp()


def hungarian_project(P):
    """Project soft permutation to hard via Hungarian algorithm."""
    cost = -P.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    P_hard = torch.zeros_like(P)
    P_hard[row_ind, col_ind] = 1.0
    return P_hard


class JointModel(torch.nn.Module):
    """Joint differentiable model for ordering and pairing."""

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
        """Extract hard permutation, using many Sinkhorn iters for sharp matrices."""
        with torch.no_grad():
            P_order = sinkhorn(self.log_alpha_order, n_iters=n_sinkhorn, temp=temp)
            P_pair = sinkhorn(self.log_alpha_pair, n_iters=n_sinkhorn, temp=temp)

            order_assign = hungarian_project(P_order)
            pair_assign = hungarian_project(P_pair)

            order_map = order_assign.argmax(dim=1).tolist()
            pair_map = pair_assign.argmax(dim=1).tolist()

            perm = []
            for k in range(48):
                perm.append(self.inp_indices[order_map[k]])
                perm.append(self.out_indices[pair_map[k]])
            perm.append(self.final_idx)

        return perm

    def init_from_perm(self, perm, strength=5.0):
        """Initialize log_alphas from an existing permutation."""
        inp_to_seq = {idx: seq for seq, idx in enumerate(self.inp_indices)}
        out_to_seq = {idx: seq for seq, idx in enumerate(self.out_indices)}

        with torch.no_grad():
            self.log_alpha_order.zero_()
            self.log_alpha_pair.zero_()
            for k in range(48):
                inp_seq = inp_to_seq[perm[k * 2]]
                out_seq = out_to_seq[perm[k * 2 + 1]]
                self.log_alpha_order[k, inp_seq] = strength
                self.log_alpha_pair[k, out_seq] = strength


def train_joint_v2(model, X, y_pred, n_epochs=3000, lr=0.08, temp_schedule=None,
                   verbose=True, compute_mse_fn=None, pieces=None,
                   n_sinkhorn=30, eval_interval=50):
    """
    Train the joint model. Key improvements over v4:
    - Evaluates at multiple temperatures for hard projection
    - More frequent evaluation during low-temp regime
    - Higher n_sinkhorn for sharper matrices
    """
    if temp_schedule is None:
        temp_schedule = [
            (0.0, 1.5), (0.1, 1.0), (0.2, 0.5), (0.35, 0.2),
            (0.45, 0.15), (0.55, 0.1), (0.75, 0.07), (0.9, 0.05), (0.97, 0.03),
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

        # More frequent evaluation at low temperatures
        should_eval = (epoch + 1) % eval_interval == 0
        if temp <= 0.15 and (epoch + 1) % 25 == 0:
            should_eval = True
        if epoch == n_epochs - 1:
            should_eval = True

        if should_eval:
            # Evaluate hard MSE at multiple temperatures
            for eval_temp in sorted(set([temp, max(temp, 0.05), 0.01])):
                hard_perm = model.get_hard_perm(temp=eval_temp, n_sinkhorn=80)
                hard_mse = compute_mse_fn(X, y_pred, hard_perm, pieces)

                if hard_mse < best_hard_mse:
                    best_hard_mse = hard_mse
                    best_perm = list(hard_perm)

            if verbose and (epoch + 1) % eval_interval == 0:
                print(f"  Epoch {epoch+1:5d}/{n_epochs}: soft={loss.item():.6f} "
                      f"best_hard={best_hard_mse:.6f} "
                      f"temp={temp:.4f} lr={scheduler.get_last_lr()[0]:.6f}")

            if best_hard_mse < 1e-10:
                break

    return best_perm, best_hard_mse


# =====================================================================
# Main
# =====================================================================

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
        result_data = json.load(f)

    best_perm = result_data['permutation']
    best_mse = evaluator.full_pass(best_perm)
    print(f"Starting from result.json: MSE={best_mse:.6f}")

    overall_best_perm = list(best_perm)
    overall_best_mse = best_mse

    # =================================================================
    # Phase 1: Exhaustive cost matrix + Hungarian re-pairing
    # =================================================================
    print(f"\n{'='*60}")
    print(f"=== Phase 1: Cost matrix + Hungarian re-pairing ===")
    print(f"{'='*60}")

    perm = list(best_perm)
    for cycle in range(5):
        print(f"\n--- Re-pairing cycle {cycle+1} ---")

        perm, n_changes, mse = hungarian_repairing(
            evaluator, perm, out_indices, verbose=True
        )

        if n_changes == 0:
            print("  No changes from Hungarian. Converged.")
            break

        # Polish the re-paired result
        print("  Polishing...")
        perm, mse = polish(evaluator, perm, verbose=True)

        if mse < overall_best_mse:
            overall_best_mse = mse
            overall_best_perm = list(perm)
            print(f"  ** New overall best: MSE={overall_best_mse:.6f}")

        if overall_best_mse < 1e-10:
            break

    # =================================================================
    # Phase 2: Improved joint Sinkhorn
    # =================================================================
    if overall_best_mse > 1e-10:
        print(f"\n{'='*60}")
        print(f"=== Phase 2: Improved Sinkhorn (3 runs) ===")
        print(f"{'='*60}")

        sinkhorn_configs = [
            # (n_epochs, lr, temp_schedule, n_sinkhorn, strength, noise_std, desc)
            (3000, 0.08, [
                (0.0, 1.5), (0.1, 1.0), (0.2, 0.5), (0.35, 0.2),
                (0.45, 0.15), (0.55, 0.1), (0.75, 0.07), (0.9, 0.05),
            ], 30, 5.0, 0.1, "long low-temp focus, n_sink=30"),

            (3000, 0.05, [
                (0.0, 1.0), (0.15, 0.5), (0.25, 0.2), (0.35, 0.15),
                (0.45, 0.1), (0.65, 0.08), (0.8, 0.05), (0.95, 0.03),
            ], 40, 8.0, 0.05, "very slow, strong init, n_sink=40"),

            (3000, 0.10, [
                (0.0, 2.0), (0.1, 1.0), (0.2, 0.5), (0.3, 0.2),
                (0.4, 0.15), (0.5, 0.1), (0.7, 0.07), (0.85, 0.05), (0.95, 0.03),
            ], 30, 3.0, 0.2, "weaker init, more exploration"),
        ]

        for run_idx, (n_ep, lr, temp_sched, n_sink, strength, noise_std, desc) in enumerate(sinkhorn_configs):
            if overall_best_mse < 1e-10:
                break

            print(f"\n--- Sinkhorn {run_idx+1}/{len(sinkhorn_configs)}: {desc} ---")

            model = JointModel(pieces, inp_indices, out_indices, final_idx, device)
            model.init_from_perm(overall_best_perm, strength=strength)

            # Add noise for exploration
            with torch.no_grad():
                model.log_alpha_order.add_(
                    torch.randn_like(model.log_alpha_order) * noise_std
                )
                model.log_alpha_pair.add_(
                    torch.randn_like(model.log_alpha_pair) * noise_std
                )

            t0 = time.time()
            perm, mse = train_joint_v2(
                model, X, y_pred,
                n_epochs=n_ep, lr=lr, temp_schedule=temp_sched,
                verbose=True, compute_mse_fn=compute_mse, pieces=pieces,
                n_sinkhorn=n_sink, eval_interval=50
            )
            elapsed = time.time() - t0
            print(f"  Sinkhorn done in {elapsed:.0f}s, best hard MSE={mse:.6f}")

            # Polish
            print("  Polishing...")
            perm, mse = polish(evaluator, perm, verbose=True)

            if mse < overall_best_mse:
                overall_best_mse = mse
                overall_best_perm = list(perm)
                print(f"  ** New overall best: MSE={overall_best_mse:.6f}")

            # Try Hungarian re-pairing on Sinkhorn result
            if overall_best_mse > 1e-10:
                print("  Hungarian re-pairing on Sinkhorn result...")
                rp_perm, n_ch, rp_mse = hungarian_repairing(
                    evaluator, perm, out_indices, verbose=True
                )
                if n_ch > 0:
                    rp_perm, rp_mse = polish(evaluator, rp_perm, verbose=True)
                    if rp_mse < overall_best_mse:
                        overall_best_mse = rp_mse
                        overall_best_perm = list(rp_perm)
                        print(f"  ** New best (re-paired): MSE={overall_best_mse:.6f}")

    # =================================================================
    # Phase 3: Random perturbation + re-polish
    # =================================================================
    if overall_best_mse > 1e-10:
        print(f"\n{'='*60}")
        print(f"=== Phase 3: Random perturbation ({20} trials) ===")
        print(f"{'='*60}")

        random.seed(42)
        for trial in range(20):
            if overall_best_mse < 1e-10:
                break

            perm = list(overall_best_perm)
            n_swaps = random.randint(2, 6)
            positions = random.sample(range(48), n_swaps)

            # Rotate out pieces among selected positions
            out_pieces = [perm[p * 2 + 1] for p in positions]
            random.shuffle(out_pieces)
            for i, p in enumerate(positions):
                perm[p * 2 + 1] = out_pieces[i]

            mse_perturbed = evaluator.full_pass(perm)
            perm, mse = polish(evaluator, perm, verbose=False)

            improved = " ** NEW BEST" if mse < overall_best_mse else ""
            print(f"  Trial {trial+1:2d}: perturb {n_swaps} blocks, "
                  f"{mse_perturbed:.4f} -> {mse:.6f}{improved}")

            if mse < overall_best_mse:
                overall_best_mse = mse
                overall_best_perm = list(perm)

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

    # Save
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
