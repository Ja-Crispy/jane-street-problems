"""
pair.py -- Pairing inp/out layers via cost matrix + Hungarian algorithm.

Three cost functions:
  A) norm_variance:  var of per-sample output norms. Correct pairs = stable.
  B) hybrid:         combine pred_contribution variance with norm stability.
  C) spectral:       rank structure of delta matrix. Correct pairs = meaningful rank.

Validation:
  - Cross-validation: run Hungarian on two 5K-sample halves independently.
    If both halves agree on all 48 pairs, the cost function is discriminative.
  - Sanity check: run agreed pairing through evaluate.py with random orderings.
    Median MSE should be in 0.5-1.0 range (Yi's Phase 1 Hungarian gave ~0.7).
    If MSE > 2.0, the pairing is wrong regardless of cross-validation agreement.
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import time
import random

from evaluate import (
    load_pieces, load_data, separate_pieces,
    make_random_perm, compute_mse
)


# -- Cost functions ------------------------------------------------------------

def compute_all_deltas(X, pieces, inp_indices, out_indices):
    """
    Precompute delta = out(relu(inp(X))) for all 48x48 (inp, out) combinations.
    Returns dict {(i_seq, j_seq): delta_tensor} where i_seq/j_seq are sequential
    indices (0-47) into inp_indices/out_indices.

    Also returns h_cache = {i_seq: h_tensor} for the ReLU outputs, since
    each inp layer's h is shared across all out pairings.
    """
    h_cache = {}
    for i_seq, inp_idx in enumerate(inp_indices):
        inp_p = pieces[inp_idx]
        h = F.relu(F.linear(X, inp_p['weight'], inp_p['bias']))  # (N, 96)
        h_cache[i_seq] = h
    return h_cache


def cost_norm_variance(h_cache, pieces, out_indices):
    """
    Cost A: variance of per-sample output norms.
    Correct pairs produce residuals with consistent magnitude.
    Wrong pairs are erratic.
    cost[i][j] = var(||delta_ij||_2 over samples)
    """
    n_inp = len(h_cache)
    n_out = len(out_indices)
    cost = torch.zeros(n_inp, n_out)
    for j_seq, out_idx in enumerate(out_indices):
        out_p = pieces[out_idx]
        for i_seq, h in h_cache.items():
            delta = F.linear(h, out_p['weight'], out_p['bias'])  # (N, 48)
            norms = delta.norm(dim=1)  # (N,)
            cost[i_seq, j_seq] = norms.var().item()
    return cost


def cost_hybrid(h_cache, pieces, out_indices, final_piece, X, y_pred):
    """
    Cost B: hybrid of prediction contribution variance and norm stability.

    For each (inp_i, out_j):
      delta = out_j(relu(inp_i(X)))
      pred_contribution = delta @ final_w.T   (what this block adds to prediction)
      norm_stability = delta.norm(dim=1).std() / delta.norm(dim=1).mean()  (CV)

    Correct pairs: structured pred_contribution (moderate variance, meaningful signal)
    Wrong pairs: near-zero or explosive pred_contribution

    Cost = -pred_contribution.var() * (1 / (1 + norm_CV))
    Negate variance because higher = better (more signal), penalize by instability.
    """
    final_w = final_piece['weight']  # (1, 48)
    n_inp = len(h_cache)
    n_out = len(out_indices)
    cost = torch.zeros(n_inp, n_out)
    for j_seq, out_idx in enumerate(out_indices):
        out_p = pieces[out_idx]
        for i_seq, h in h_cache.items():
            delta = F.linear(h, out_p['weight'], out_p['bias'])  # (N, 48)
            pred_contrib = F.linear(delta, final_w)  # (N, 1)
            pred_var = pred_contrib.var().item()
            norms = delta.norm(dim=1)
            mean_norm = norms.mean().item()
            if mean_norm > 0:
                cv = norms.std().item() / mean_norm
            else:
                cv = 100.0
            # Negative because Hungarian minimizes; we want high pred_var, low cv
            cost[i_seq, j_seq] = -pred_var / (1.0 + cv)
    return cost


def cost_spectral(h_cache, pieces, out_indices):
    """
    Cost C: effective rank of delta matrix.
    Correct pairs have meaningful rank structure (the residual does something).
    Wrong pairs have degenerate rank (near-zero or random noise).

    Effective rank = exp(entropy of normalized singular values).
    Cost = -effective_rank (we want high rank = correct pair).
    """
    n_inp = len(h_cache)
    n_out = len(out_indices)
    cost = torch.zeros(n_inp, n_out)

    # Use a subset of samples for SVD speed (1000 samples is enough)
    sample_size = min(1000, next(iter(h_cache.values())).shape[0])

    for j_seq, out_idx in enumerate(out_indices):
        out_p = pieces[out_idx]
        for i_seq, h in h_cache.items():
            delta = F.linear(h[:sample_size], out_p['weight'], out_p['bias'])
            # SVD to get singular values
            s = torch.linalg.svdvals(delta)
            # Normalize to probability distribution
            s_norm = s / (s.sum() + 1e-10)
            # Shannon entropy
            entropy = -(s_norm * torch.log(s_norm + 1e-10)).sum().item()
            effective_rank = np.exp(entropy)
            cost[i_seq, j_seq] = -effective_rank
    return cost


# -- Hungarian + cross-validation ----------------------------------------------

def run_hungarian(cost_matrix):
    """Run Hungarian algorithm. Returns list of (inp_seq, out_seq) pairs."""
    row_ind, col_ind = linear_sum_assignment(cost_matrix.numpy())
    return list(zip(row_ind.tolist(), col_ind.tolist()))


def hungarian_gap(cost_matrix, assignment):
    """
    Compute gap between optimal assignment cost and next-best.
    Larger gap = more confident assignment.
    """
    optimal_cost = sum(cost_matrix[i, j].item() for i, j in assignment)
    # Greedy approximation of next-best: for each pair, find the cost
    # increase if we forced a different assignment for that pair
    gaps = []
    for i, j in assignment:
        row_costs = sorted(cost_matrix[i].tolist())
        if len(row_costs) >= 2:
            assigned_cost = cost_matrix[i, j].item()
            if abs(assigned_cost - row_costs[0]) < 1e-10:
                gap = row_costs[1] - row_costs[0]
            else:
                gap = assigned_cost - row_costs[0]
            gaps.append(gap)
    return optimal_cost, np.mean(gaps), np.min(gaps)


def cross_validate_pairing(X, pieces, inp_indices, out_indices, cost_fn, cost_fn_name):
    """
    Split data in half, run cost function + Hungarian on each half independently.
    Returns (assignment, n_agree, n_disagree).
    """
    N = X.shape[0]
    mid = N // 2
    X1, X2 = X[:mid], X[mid:]

    # Compute h_cache for each half
    h1 = {}
    h2 = {}
    for i_seq, inp_idx in enumerate(inp_indices):
        inp_p = pieces[inp_idx]
        h1[i_seq] = F.relu(F.linear(X1, inp_p['weight'], inp_p['bias']))
        h2[i_seq] = F.relu(F.linear(X2, inp_p['weight'], inp_p['bias']))

    # Build cost matrices for each half
    if cost_fn_name == 'norm_variance':
        c1 = cost_norm_variance(h1, pieces, out_indices)
        c2 = cost_norm_variance(h2, pieces, out_indices)
    elif cost_fn_name == 'hybrid':
        final_idx = None
        for idx, p in pieces.items():
            if tuple(p['weight'].shape) == (1, 48):
                final_idx = idx
                break
        final_p = pieces[final_idx]
        y1 = torch.zeros(mid)  # placeholder, not used in hybrid cost
        y2 = torch.zeros(N - mid)
        c1 = cost_hybrid(h1, pieces, out_indices, final_p, X1, y1)
        c2 = cost_hybrid(h2, pieces, out_indices, final_p, X2, y2)
    elif cost_fn_name == 'spectral':
        c1 = cost_spectral(h1, pieces, out_indices)
        c2 = cost_spectral(h2, pieces, out_indices)
    else:
        raise ValueError(f"Unknown cost function: {cost_fn_name}")

    assign1 = run_hungarian(c1)
    assign2 = run_hungarian(c2)

    # Compare: convert to dict for easy lookup
    d1 = {i: j for i, j in assign1}
    d2 = {i: j for i, j in assign2}

    agree = sum(1 for i in range(48) if d1[i] == d2[i])
    disagree = 48 - agree

    return assign1, assign2, agree, disagree


# -- Sanity check: pairing + random orderings ---------------------------------

def sanity_check_pairing(assignment, inp_indices, out_indices, final_idx,
                         X, y_pred, pieces, n_trials=10):
    """
    Test a pairing with n_trials random orderings.
    Returns list of MSEs. Median should be 0.5-1.0 for a correct pairing.
    If > 2.0, pairing is likely wrong.
    """
    # Build pairing map: inp_seq -> out_seq -> actual piece indices
    pair_map = {}
    for i_seq, j_seq in assignment:
        pair_map[i_seq] = j_seq

    mses = []
    for trial in range(n_trials):
        random.seed(trial * 137)
        order = list(range(48))
        random.shuffle(order)

        perm = []
        for block_pos in range(48):
            i_seq = order[block_pos]
            j_seq = pair_map[i_seq]
            perm.extend([inp_indices[i_seq], out_indices[j_seq]])
        perm.append(final_idx)

        mse = compute_mse(X, y_pred, perm, pieces)
        mses.append(mse)

    return mses


def assignment_to_perm(assignment, inp_indices, out_indices, final_idx, order=None):
    """
    Convert a sequential assignment + ordering to a flat permutation.
    assignment: list of (inp_seq, out_seq) pairs
    order: list of 48 inp_seq values in execution order (default: 0..47)
    """
    pair_map = {i: j for i, j in assignment}
    if order is None:
        order = list(range(48))
    perm = []
    for i_seq in order:
        j_seq = pair_map[i_seq]
        perm.extend([inp_indices[i_seq], out_indices[j_seq]])
    perm.append(final_idx)
    return perm


# -- Main ----------------------------------------------------------------------

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)
    final_piece = pieces[final_idx]

    print(f"\n=== Computing h_cache (48 inp layers x {X.shape[0]} samples) ===")
    t0 = time.time()
    h_cache = compute_all_deltas(X, pieces, inp_indices, out_indices)
    print(f"Done in {time.time()-t0:.1f} sec")

    # Compute all three cost matrices
    results = {}
    for name, fn in [
        ('norm_variance', lambda: cost_norm_variance(h_cache, pieces, out_indices)),
        ('hybrid', lambda: cost_hybrid(h_cache, pieces, out_indices, final_piece, X, y_pred)),
        ('spectral', lambda: cost_spectral(h_cache, pieces, out_indices)),
    ]:
        print(f"\n=== Cost function: {name} ===")
        t0 = time.time()
        cost = fn()
        elapsed = time.time() - t0
        print(f"Computed in {elapsed:.1f} sec")

        assignment = run_hungarian(cost)
        opt_cost, mean_gap, min_gap = hungarian_gap(cost, assignment)
        print(f"Optimal cost: {opt_cost:.4f}")
        print(f"Assignment confidence -- mean gap: {mean_gap:.6f}, min gap: {min_gap:.6f}")

        results[name] = {'cost': cost, 'assignment': assignment, 'time': elapsed}

    # Cross-validation for each cost function
    print(f"\n{'='*60}")
    print(f"=== Cross-validation (5K/5K split) ===")
    print(f"{'='*60}")
    for name in ['norm_variance', 'hybrid', 'spectral']:
        print(f"\n--- {name} ---")
        t0 = time.time()
        a1, a2, agree, disagree = cross_validate_pairing(
            X, pieces, inp_indices, out_indices, None, name
        )
        print(f"Agreement: {agree}/48, Disagreement: {disagree}/48  ({time.time()-t0:.1f} sec)")
        if agree == 48:
            print("  PERFECT cross-validation agreement!")
        else:
            print(f"  WARNING: {disagree} pairs disagree across halves")

    # Sanity check: best cost function's pairing with random orderings
    print(f"\n{'='*60}")
    print(f"=== Sanity check: pairing + random orderings ===")
    print(f"{'='*60}")
    for name in ['norm_variance', 'hybrid', 'spectral']:
        assignment = results[name]['assignment']
        mses = sanity_check_pairing(
            assignment, inp_indices, out_indices, final_idx,
            X, y_pred, pieces, n_trials=10
        )
        median_mse = np.median(mses)
        mean_mse = np.mean(mses)
        verdict = "GOOD" if median_mse < 1.5 else ("SUSPECT" if median_mse < 3.0 else "BAD")
        print(f"\n{name}:")
        print(f"  MSE (10 random orderings): median={median_mse:.4f}, mean={mean_mse:.4f}")
        print(f"  range: [{min(mses):.4f}, {max(mses):.4f}]")
        print(f"  Verdict: {verdict}")

    # Pick the best pairing
    print(f"\n{'='*60}")
    print(f"=== Selecting best pairing ===")
    print(f"{'='*60}")
    best_name = min(results.keys(), key=lambda n: np.median(
        sanity_check_pairing(
            results[n]['assignment'], inp_indices, out_indices, final_idx,
            X, y_pred, pieces, n_trials=5
        )
    ))
    best_assignment = results[best_name]['assignment']
    print(f"Best cost function: {best_name}")
    print(f"\nPairing (inp_piece -> out_piece):")
    for i_seq, j_seq in sorted(best_assignment):
        print(f"  piece_{inp_indices[i_seq]:2d} <-> piece_{out_indices[j_seq]:2d}")

    # Save pairing for order.py
    import json
    pairing_data = {
        'cost_function': best_name,
        'assignment': best_assignment,
        'inp_indices': inp_indices,
        'out_indices': out_indices,
        'final_idx': final_idx,
    }
    out_path = 'E:/work/projects/jane-street/feb-2026/pairing.json'
    with open(out_path, 'w') as f:
        json.dump(pairing_data, f, indent=2)
    print(f"\nPairing saved to {out_path}")


if __name__ == '__main__':
    main()
