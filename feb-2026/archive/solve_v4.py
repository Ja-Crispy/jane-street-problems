"""
solve_v4.py -- Joint Gumbel-Sinkhorn optimization of ordering AND pairing.

Previous attempts failed because:
  - v1 (2-opt only): stuck at MSE ~0.35 (pairing floor)
  - v2 (SA): no improvement over 2-opt (random search in 10^121 space is hopeless)
  - v3 (Sinkhorn pairing, fixed ordering): soft loss drops but hard MSE doesn't
    because wrong ordering makes pairing gradients point wrong

This version: jointly optimize BOTH the ordering permutation and the pairing
permutation via differentiable Sinkhorn relaxation. This is essentially Yi's
Gumbel-Sinkhorn approach.

Two 48x48 learnable log-alpha matrices:
  - log_alpha_order: maps positions to inp layers
  - log_alpha_pair:  maps positions to out layers

Full batch, long training, careful temperature annealing.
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
    """
    Joint differentiable model for ordering and pairing.

    At each position k:
      soft_inp[k] = weighted combination of all inp layers, weighted by P_order[k,:]
      soft_out[k] = weighted combination of all out layers, weighted by P_pair[k,:]
    """

    def __init__(self, pieces, inp_indices, out_indices, final_idx, device):
        super().__init__()
        self.device = device
        self.inp_indices = inp_indices
        self.out_indices = out_indices
        self.final_idx = final_idx

        # Stack all inp and out weights/biases
        self.inp_W = torch.stack([pieces[i]['weight'] for i in inp_indices]).to(device)  # (48, 96, 48)
        self.inp_B = torch.stack([pieces[i]['bias'] for i in inp_indices]).to(device)    # (48, 96)
        self.out_W = torch.stack([pieces[i]['weight'] for i in out_indices]).to(device)  # (48, 48, 96)
        self.out_B = torch.stack([pieces[i]['bias'] for i in out_indices]).to(device)    # (48, 48)
        self.final_W = pieces[final_idx]['weight'].to(device)  # (1, 48)
        self.final_B = pieces[final_idx]['bias'].to(device)    # (1,)

        # Learnable permutation logits
        self.log_alpha_order = torch.nn.Parameter(torch.zeros(48, 48, device=device))
        self.log_alpha_pair = torch.nn.Parameter(torch.zeros(48, 48, device=device))

    def forward(self, X, temp=1.0):
        P_order = sinkhorn(self.log_alpha_order, temp=temp)
        P_pair = sinkhorn(self.log_alpha_pair, temp=temp)

        # Compute soft weights for each position
        # P_order: (48, 48), inp_W: (48, 96, 48) -> (48, 96, 48)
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

    def get_hard_perm(self, temp=0.01):
        """Extract hard permutation from current soft matrices."""
        with torch.no_grad():
            P_order = sinkhorn(self.log_alpha_order, temp=temp)
            P_pair = sinkhorn(self.log_alpha_pair, temp=temp)

            order_assign = hungarian_project(P_order)
            pair_assign = hungarian_project(P_pair)

            # Convert to flat permutation
            order_map = order_assign.argmax(dim=1).tolist()  # position -> inp_seq
            pair_map = pair_assign.argmax(dim=1).tolist()    # position -> out_seq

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


def train_joint(model, X, y_pred, n_epochs=1000, lr=0.1, temp_schedule=None,
                verbose=True, compute_mse_fn=None, pieces=None):
    """
    Train the joint model with gradient descent.

    temp_schedule: list of (epoch_fraction, temperature) pairs
    """
    if temp_schedule is None:
        temp_schedule = [
            (0.0, 2.0),
            (0.3, 1.0),
            (0.6, 0.5),
            (0.8, 0.2),
            (0.9, 0.1),
            (1.0, 0.05),
        ]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs, eta_min=lr/50)

    best_hard_mse = float('inf')
    best_perm = None

    for epoch in range(n_epochs):
        # Temperature from schedule
        frac = epoch / max(n_epochs - 1, 1)
        temp = temp_schedule[0][1]
        for f, t in temp_schedule:
            if frac >= f:
                temp = t

        pred = model(X, temp=temp)
        loss = ((pred - y_pred) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 50 == 0 or epoch == n_epochs - 1:
            hard_perm = model.get_hard_perm(temp=temp)
            hard_mse = compute_mse_fn(X, y_pred, hard_perm, pieces)

            if hard_mse < best_hard_mse:
                best_hard_mse = hard_mse
                best_perm = list(hard_perm)

            if verbose:
                print(f"  Epoch {epoch+1:5d}/{n_epochs}: soft_loss={loss.item():.6f} "
                      f"hard_MSE={hard_mse:.6f} best={best_hard_mse:.6f} "
                      f"temp={temp:.4f} lr={scheduler.get_last_lr()[0]:.6f}")

            if best_hard_mse < 1e-10:
                break

    return best_perm, best_hard_mse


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

    # Final alternating cycles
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


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)

    evaluator = CachedEvaluator(X, y_pred, pieces, device)

    # Build joint model
    model = JointModel(pieces, inp_indices, out_indices, final_idx, device)

    overall_best_mse = float('inf')
    overall_best_perm = None

    # Strategy: multiple Sinkhorn runs with different initializations,
    # each followed by 2-opt polishing

    configs = [
        # (init_type, n_epochs, lr, temp_schedule, description)
        ("warm", 1500, 0.15, [
            (0.0, 3.0), (0.2, 2.0), (0.4, 1.0), (0.6, 0.5),
            (0.75, 0.2), (0.85, 0.1), (0.95, 0.05),
        ], "warm start from hybrid pairing, slow anneal"),
        ("cold", 1500, 0.20, [
            (0.0, 5.0), (0.2, 3.0), (0.4, 1.5), (0.6, 0.8),
            (0.75, 0.3), (0.85, 0.1), (0.95, 0.05),
        ], "cold start (random init), hot start"),
        ("warm", 1500, 0.10, [
            (0.0, 2.0), (0.3, 1.0), (0.5, 0.5), (0.7, 0.2),
            (0.85, 0.1), (0.95, 0.03),
        ], "warm start, lower lr, tighter anneal"),
    ]

    # Load initial pairing for warm starts
    pairing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairing.json')
    init_perm = None
    if os.path.exists(pairing_path):
        with open(pairing_path) as f:
            pairing_data = json.load(f)
        from pair import assignment_to_perm
        assignment = [tuple(pair) for pair in pairing_data['assignment']]
        # Find best initial ordering
        best_mse = float('inf')
        for seed in range(20):
            random.seed(seed)
            order = list(range(48))
            random.shuffle(order)
            perm = assignment_to_perm(assignment, inp_indices, out_indices, final_idx, order)
            mse = compute_mse(X, y_pred, perm, pieces)
            if mse < best_mse:
                best_mse = mse
                init_perm = perm
        print(f"Initial pairing MSE: {best_mse:.4f}")

    for run_idx, (init_type, n_epochs, lr, temp_sched, desc) in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"=== Run {run_idx+1}/{len(configs)}: {desc} ===")
        print(f"{'='*60}")

        # Re-initialize model
        model = JointModel(pieces, inp_indices, out_indices, final_idx, device)

        if init_type == "warm" and init_perm is not None:
            model.init_from_perm(init_perm, strength=3.0)
            print("Initialized from hybrid pairing")
        else:
            # Random initialization with small values
            with torch.no_grad():
                model.log_alpha_order.normal_(0, 0.1)
                model.log_alpha_pair.normal_(0, 0.1)
            print("Random initialization")

        print(f"\n--- Sinkhorn optimization ({n_epochs} epochs, lr={lr}) ---")
        t0 = time.time()
        perm, mse = train_joint(
            model, X, y_pred,
            n_epochs=n_epochs, lr=lr, temp_schedule=temp_sched,
            verbose=True, compute_mse_fn=compute_mse, pieces=pieces
        )
        elapsed = time.time() - t0
        print(f"Sinkhorn done in {elapsed:.0f}s, hard MSE={mse:.6f}")

        # Polish with 2-opt
        print(f"\n--- 2-opt polishing ---")
        perm, mse = polish(evaluator, perm, verbose=True)

        if mse < overall_best_mse:
            overall_best_mse = mse
            overall_best_perm = list(perm)
            print(f"** New overall best: MSE={overall_best_mse:.6f}")

        if overall_best_mse < 1e-10:
            break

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
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == '__main__':
    main()
