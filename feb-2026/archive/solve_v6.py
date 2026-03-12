"""
solve_v6.py -- Multi-start Sinkhorn exploration.

Key insight from v5: strong warm starts get TRAPPED. Weak inits with noise
EXPLORE different basins. v5 Run 3 (strength=3, noise=0.2) found MSE=0.304
while Runs 1-2 (strength=5-8) stayed at 0.323.

Strategy: MANY Sinkhorn runs with diverse initializations.
Each run: weak init -> 2000 epoch Sinkhorn -> polish -> keep best.

Goal: find a basin where the polished MSE < 0.30 or ideally approaches 0.
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import json
import time
import random
import hashlib
import os

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    validate_perm
)
from order import combined_2opt_sweep, insertion_sweep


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


def train_run(model, X, y_pred, n_epochs, lr, temp_schedule, n_sinkhorn,
              compute_mse_fn, pieces, verbose=True, label=""):
    """Single Sinkhorn training run. Returns (best_perm, best_hard_mse)."""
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

        # Evaluate hard MSE
        should_eval = (epoch + 1) % 100 == 0
        if temp <= 0.15 and (epoch + 1) % 25 == 0:
            should_eval = True
        if epoch == n_epochs - 1:
            should_eval = True

        if should_eval:
            for eval_temp in sorted(set([temp, max(temp, 0.05), 0.01])):
                hard_perm = model.get_hard_perm(temp=eval_temp, n_sinkhorn=80)
                hard_mse = compute_mse_fn(X, y_pred, hard_perm, pieces)
                if hard_mse < best_hard_mse:
                    best_hard_mse = hard_mse
                    best_perm = list(hard_perm)

            if best_hard_mse < 1e-10:
                break

    if verbose:
        print(f"  {label}: best_hard={best_hard_mse:.4f}", end="", flush=True)

    return best_perm, best_hard_mse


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

    # Temperature schedules to try
    schedules = [
        [  # Schedule A: gradual descent
            (0.0, 2.0), (0.1, 1.0), (0.2, 0.5), (0.3, 0.2),
            (0.4, 0.15), (0.5, 0.1), (0.7, 0.07), (0.85, 0.05), (0.95, 0.03),
        ],
        [  # Schedule B: fast to low temp
            (0.0, 1.5), (0.05, 0.5), (0.15, 0.2), (0.25, 0.15),
            (0.35, 0.1), (0.6, 0.07), (0.8, 0.05), (0.95, 0.03),
        ],
        [  # Schedule C: very slow descent, lots of time at 0.1
            (0.0, 3.0), (0.1, 1.5), (0.2, 0.5), (0.3, 0.2),
            (0.4, 0.1), (0.75, 0.07), (0.9, 0.05),
        ],
        [  # Schedule D: start hot, quick to temp=0.1
            (0.0, 5.0), (0.05, 2.0), (0.1, 1.0), (0.15, 0.5),
            (0.2, 0.2), (0.3, 0.1), (0.6, 0.07), (0.8, 0.05),
        ],
    ]

    n_runs = 20
    print(f"\n=== {n_runs} exploration runs ===\n")

    for run in range(n_runs):
        if overall_best_mse < 1e-10:
            break

        t0 = time.time()
        torch.manual_seed(run * 137 + 42)
        random.seed(run * 137 + 42)

        # Vary hyperparameters across runs
        sched = schedules[run % len(schedules)]
        lr = random.choice([0.05, 0.08, 0.10, 0.12, 0.15])
        n_sink = random.choice([20, 25, 30])
        n_epochs = random.choice([1500, 2000, 2500])
        strength = random.choice([1.0, 2.0, 3.0])
        noise_std = random.choice([0.15, 0.2, 0.3, 0.5])

        # Randomly choose init: cold (random) or warm (from best)
        init_type = random.choice(["warm", "warm", "cold"])  # 2/3 warm, 1/3 cold

        model = JointModel(pieces, inp_indices, out_indices, final_idx, device)

        if init_type == "warm":
            model.init_from_perm(overall_best_perm, strength=strength)
            with torch.no_grad():
                model.log_alpha_order.add_(
                    torch.randn_like(model.log_alpha_order) * noise_std
                )
                model.log_alpha_pair.add_(
                    torch.randn_like(model.log_alpha_pair) * noise_std
                )
            init_label = f"warm(s={strength},n={noise_std})"
        else:
            with torch.no_grad():
                model.log_alpha_order.normal_(0, 0.3)
                model.log_alpha_pair.normal_(0, 0.3)
            init_label = "cold"

        label = f"Run {run+1:2d}: {init_label} lr={lr} ep={n_epochs} sink={n_sink}"
        print(f"{label}", end=" ", flush=True)

        perm, sinkhorn_mse = train_run(
            model, X, y_pred, n_epochs, lr, sched, n_sink,
            compute_mse, pieces, verbose=True, label="Sinkhorn"
        )

        # Polish
        perm, polished_mse = polish(evaluator, perm)
        elapsed = time.time() - t0

        improved = ""
        if polished_mse < overall_best_mse:
            overall_best_mse = polished_mse
            overall_best_perm = list(perm)
            improved = " ** NEW BEST"

        print(f" -> polish={polished_mse:.6f} ({elapsed:.0f}s){improved}")

    # Final result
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
