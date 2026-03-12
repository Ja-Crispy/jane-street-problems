"""
solve_v3.py -- Differentiable pairing via Sinkhorn + gradient descent.

Our thesis "skip Gumbel-Sinkhorn" was wrong for pairing. The cost functions
we tried (norm_variance, hybrid, spectral) only get ~80% of pairs right,
and combinatorial search (2-opt, 3-opt, SA) can't fix the rest.

The fix: use gradient-based optimization through a differentiable relaxation
of the pairing permutation. This is the key technique from Yi's solution.

Pipeline:
  1. Fix ordering from best 2-opt result
  2. Optimize pairing via Sinkhorn gradient descent (soft permutation)
  3. Project to hard pairing via Hungarian
  4. Re-run combined 2-opt for ordering + pairing refinement
  5. Repeat until MSE=0 or convergence
"""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import json
import time
import random
import os
import math

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    validate_perm, make_random_perm
)
from pair import assignment_to_perm
from order import combined_2opt_sweep, insertion_sweep


def sinkhorn_normalize(log_alpha, n_iters=20, temp=1.0):
    """Convert log_alpha to doubly-stochastic matrix via Sinkhorn."""
    log_alpha = log_alpha / temp
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)
    return log_alpha.exp()


def gumbel_sinkhorn(log_alpha, n_iters=20, temp=1.0, noise_factor=1.0):
    """Gumbel-Sinkhorn: add Gumbel noise for exploration, then normalize."""
    noise = -torch.log(-torch.log(torch.rand_like(log_alpha) + 1e-20) + 1e-20)
    log_alpha_noisy = (log_alpha + noise * noise_factor) / temp
    for _ in range(n_iters):
        log_alpha_noisy = log_alpha_noisy - torch.logsumexp(
            log_alpha_noisy, dim=1, keepdim=True
        )
        log_alpha_noisy = log_alpha_noisy - torch.logsumexp(
            log_alpha_noisy, dim=0, keepdim=True
        )
    return log_alpha_noisy.exp()


class SoftPairingModel(torch.nn.Module):
    """
    Differentiable forward pass with soft pairing.

    The ordering (which inp layer at each position) is fixed.
    The pairing (which out layer at each position) is a soft permutation
    parameterized by a 48x48 learnable matrix.
    """

    def __init__(self, pieces, ordering_inp_indices, out_indices, final_idx, device):
        super().__init__()
        self.device = device
        self.n_blocks = 48

        # Stack inp weights/biases in ordering sequence
        self.inp_W = []  # list of (96, 48) tensors
        self.inp_B = []  # list of (96,) tensors
        for idx in ordering_inp_indices:
            self.inp_W.append(pieces[idx]['weight'])
            self.inp_B.append(pieces[idx]['bias'])

        # Stack all out weights/biases
        self.out_W = torch.stack([pieces[idx]['weight'] for idx in out_indices])  # (48, 48, 96)
        self.out_B = torch.stack([pieces[idx]['bias'] for idx in out_indices])    # (48, 48)

        # Final layer
        self.final_W = pieces[final_idx]['weight']  # (1, 48)
        self.final_B = pieces[final_idx]['bias']     # (1,)

        # Learnable pairing logits
        self.log_alpha = torch.nn.Parameter(torch.zeros(48, 48, device=device))

    def forward(self, X, temp=1.0, noise_factor=0.0, use_hard=False):
        """
        Forward pass with soft pairing.

        Args:
            X: input data (N, 48)
            temp: Sinkhorn temperature (lower = more permutation-like)
            noise_factor: Gumbel noise strength (0 = deterministic)
            use_hard: if True, use Hungarian projection instead of soft
        """
        if use_hard:
            # Project to hard permutation
            with torch.no_grad():
                P = sinkhorn_normalize(self.log_alpha, temp=temp)
                cost = -P.detach().cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(cost)
                P_hard = torch.zeros_like(P)
                P_hard[row_ind, col_ind] = 1.0
            P = P_hard
        elif noise_factor > 0:
            P = gumbel_sinkhorn(self.log_alpha, temp=temp, noise_factor=noise_factor)
        else:
            P = sinkhorn_normalize(self.log_alpha, temp=temp)

        # Compute soft out weights for each position
        # P: (48, 48), out_W: (48, 48, 96) -> soft_out_W: (48, 48, 96)
        soft_out_W = torch.einsum('bj,jdo->bdo', P, self.out_W)  # (48, 48, 96)
        soft_out_B = torch.einsum('bj,jd->bd', P, self.out_B)    # (48, 48)

        x = X
        for k in range(self.n_blocks):
            h = F.relu(F.linear(x, self.inp_W[k], self.inp_B[k]))  # (N, 96)
            delta = F.linear(h, soft_out_W[k], soft_out_B[k])       # (N, 48)
            x = x + delta

        pred = F.linear(x, self.final_W, self.final_B).squeeze(-1)  # (N,)
        return pred

    def get_hard_pairing(self, temp=0.1):
        """Extract the current hard pairing via Hungarian on the soft P."""
        with torch.no_grad():
            P = sinkhorn_normalize(self.log_alpha, temp=temp)
            cost = -P.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
        return list(zip(row_ind.tolist(), col_ind.tolist()))


def optimize_pairing(model, X, y_pred, n_epochs=300, batch_size=2000,
                     lr=0.1, temp_start=1.0, temp_end=0.05,
                     noise_start=1.0, noise_end=0.0,
                     verbose=True):
    """
    Optimize the soft pairing matrix via gradient descent.
    Anneals temperature and noise over epochs.
    """
    optimizer = torch.optim.Adam([model.log_alpha], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs, eta_min=lr/10)

    N = X.shape[0]
    best_loss = float('inf')

    for epoch in range(n_epochs):
        # Temperature and noise annealing
        frac = epoch / max(n_epochs - 1, 1)
        temp = temp_start * (temp_end / temp_start) ** frac
        noise = noise_start * (1 - frac) + noise_end * frac

        # Mini-batch
        idx = torch.randperm(N)[:batch_size]
        X_batch = X[idx]
        y_batch = y_pred[idx]

        # Forward
        pred = model(X_batch, temp=temp, noise_factor=noise)
        loss = ((pred - y_batch) ** 2).mean()

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if verbose and (epoch + 1) % 20 == 0:
            # Evaluate hard pairing on full dataset
            with torch.no_grad():
                pred_hard = model(X, temp=temp, use_hard=True)
                hard_mse = ((pred_hard - y_pred) ** 2).mean().item()
            print(f"  Epoch {epoch+1:4d}/{n_epochs}: loss={loss.item():.6f} "
                  f"hard_MSE={hard_mse:.6f} temp={temp:.4f} noise={noise:.4f} "
                  f"lr={scheduler.get_last_lr()[0]:.6f}")

    return model.get_hard_pairing()


def pairing_to_perm(assignment, ordering_inp_indices, out_indices, final_idx):
    """Convert (ordering, assignment) to flat permutation."""
    perm = []
    for k in range(48):
        inp_idx = ordering_inp_indices[k]
        # Find which out layer is assigned to position k
        out_seq = None
        for i, j in assignment:
            if i == k:
                out_seq = j
                break
        perm.extend([inp_idx, out_indices[out_seq]])
    perm.append(final_idx)
    return perm


def polish(evaluator, perm, verbose=True):
    """Deterministic polishing: combined 2-opt + insertions."""
    mse = evaluator.full_pass(perm)
    if verbose:
        print(f"  Polish start: MSE={mse:.6f}")

    for round_num in range(30):
        t0 = time.time()
        perm, n_imp, mse = combined_2opt_sweep(evaluator, perm)
        elapsed = time.time() - t0
        if verbose:
            print(f"  2-opt round {round_num+1:2d}: MSE={mse:.6f}, "
                  f"improvements={n_imp}, time={elapsed:.1f}s")
        if n_imp == 0:
            break
        if mse < 1e-10:
            return perm, mse

    for round_num in range(10):
        t0 = time.time()
        perm, n_imp, mse = insertion_sweep(evaluator, perm)
        elapsed = time.time() - t0
        if verbose:
            print(f"  Insert round {round_num+1}: MSE={mse:.6f}, "
                  f"improvements={n_imp}, time={elapsed:.1f}s")
        if n_imp == 0:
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

    # Load initial pairing
    pairing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairing.json')
    with open(pairing_path) as f:
        pairing_data = json.load(f)
    assignment = [tuple(pair) for pair in pairing_data['assignment']]
    print(f"Initial pairing from {pairing_data['cost_function']}")

    # Best initial ordering + pairing from 2-opt
    best_init_perm = None
    best_init_mse = float('inf')
    for seed in range(20):
        random.seed(seed)
        order = list(range(48))
        random.shuffle(order)
        perm = assignment_to_perm(assignment, inp_indices, out_indices, final_idx, order)
        mse = compute_mse(X, y_pred, perm, pieces)
        if mse < best_init_mse:
            best_init_mse = mse
            best_init_perm = perm

    # Quick 2-opt warmup
    print(f"\n--- 2-opt warmup (from MSE={best_init_mse:.4f}) ---")
    perm, warmup_mse = polish(evaluator, best_init_perm, verbose=True)
    print(f"Warmup result: MSE={warmup_mse:.6f}")

    overall_best_perm = list(perm)
    overall_best_mse = warmup_mse

    # Iterative: Sinkhorn pairing optimization + 2-opt ordering
    for outer in range(10):
        print(f"\n{'='*60}")
        print(f"=== Outer iteration {outer+1} ===")
        print(f"{'='*60}")

        # Extract current ordering (sequence of inp piece indices)
        ordering_inp = [perm[k * 2] for k in range(48)]

        # Initialize log_alpha from current pairing
        # Find current pairing: for each position k, which out_index is used
        current_out_at_pos = [perm[k * 2 + 1] for k in range(48)]
        out_to_seq = {idx: seq for seq, idx in enumerate(out_indices)}

        init_log_alpha = torch.zeros(48, 48, device=device)
        for k in range(48):
            j = out_to_seq[current_out_at_pos[k]]
            init_log_alpha[k, j] = 5.0  # strong prior on current assignment

        # Build soft model
        model = SoftPairingModel(pieces, ordering_inp, out_indices, final_idx, device)
        model.log_alpha.data = init_log_alpha

        # Optimize pairing
        print(f"\nPhase A: Sinkhorn pairing optimization")
        print(f"  (ordering fixed, {len(ordering_inp)} blocks)")

        # Multiple rounds with different hyperparameters
        hparam_configs = [
            # (n_epochs, lr, temp_start, temp_end, noise_start, noise_end)
            (200, 0.2,  1.0,  0.1,  1.0, 0.0),
            (200, 0.1,  0.5,  0.05, 0.5, 0.0),
            (200, 0.05, 0.2,  0.02, 0.2, 0.0),
        ]

        for hp_idx, (n_ep, lr, ts, te, ns, ne) in enumerate(hparam_configs):
            print(f"\n  --- HP config {hp_idx+1}: lr={lr} temp=[{ts}->{te}] noise=[{ns}->{ne}] ---")
            new_assignment = optimize_pairing(
                model, X, y_pred,
                n_epochs=n_ep, batch_size=2000,
                lr=lr, temp_start=ts, temp_end=te,
                noise_start=ns, noise_end=ne,
                verbose=True
            )

        # Get final hard pairing
        final_assignment = model.get_hard_pairing(temp=0.01)
        new_perm = pairing_to_perm(final_assignment, ordering_inp, out_indices, final_idx)
        new_mse = compute_mse(X, y_pred, new_perm, pieces)

        # Count changes
        n_changes = sum(1 for k in range(48)
                        if new_perm[k*2+1] != perm[k*2+1])
        print(f"\nPairing result: {n_changes} out layers changed, MSE={new_mse:.6f}")

        if new_mse < overall_best_mse:
            perm = new_perm
        else:
            print(f"  (worse than current best {overall_best_mse:.6f}, keeping old)")

        # Phase B: Polish with combined 2-opt
        print(f"\nPhase B: 2-opt + insertion polishing")
        perm, mse = polish(evaluator, perm, verbose=True)

        if mse < overall_best_mse:
            overall_best_mse = mse
            overall_best_perm = list(perm)
            print(f"  ** New overall best: MSE={overall_best_mse:.6f}")

        if overall_best_mse < 1e-10:
            print(f"\nSOLVED!")
            break

        if n_changes == 0:
            print(f"\nNo pairing changes. Converged at MSE={overall_best_mse:.6f}")
            break

    # Final result
    print(f"\n{'='*60}")
    print(f"=== Final Result ===")
    print(f"{'='*60}")
    print(f"Best MSE: {overall_best_mse:.10f}")
    valid, msg = validate_perm(overall_best_perm, inp_indices, out_indices, final_idx)
    print(f"Valid: {valid} ({msg})")

    if overall_best_mse < 1e-10:
        print(f"\nSOLVED!")
        perm_str = ','.join(str(x) for x in overall_best_perm)
        print(f"Permutation: {perm_str}")

        # Verify hash
        import hashlib
        h = hashlib.sha256(perm_str.encode()).hexdigest()
        expected = "093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4"
        print(f"Hash: {h}")
        print(f"Expected: {expected}")
        print(f"Match: {'YES!' if h == expected else 'NO'}")
    else:
        print(f"\nNot solved yet. Diagnostics:")
        _, diag = diagnostic_pass(X, y_pred, overall_best_perm, pieces)
        for d in diag:
            flag = " <<<" if d['ratio'] > 0.5 else ""
            print(f"  Block {d['block']:2d}: inp={d['inp_piece']:2d} "
                  f"out={d['out_piece']:2d} ratio={d['ratio']:.4f}{flag}")

    # Save
    result = {
        'mse': overall_best_mse,
        'permutation': list(overall_best_perm),
        'solved': overall_best_mse < 1e-10,
    }
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == '__main__':
    main()
