"""
solve.py -- Full iterative pipeline for the puzzle.

The initial pairing from pair.py gets ~80% of pairs right (MSE floor ~0.35).
This script iterates:
  1. Combined 2-opt to optimize ordering (with current pairing)
  2. Re-pair using Hungarian on INTERMEDIATE activations (not raw X)
  3. Repeat until MSE=0 or convergence

The key insight: after step 1, we have an approximate ordering that gives us
real intermediate activations at each block position. Using these for pairing
is dramatically better than using raw X, because later blocks see x that has
been modified by all previous residuals (x_norm grows 12x across 48 blocks).
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import json
import time
import random
import os

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    swap_order, swap_pairing, swap_both, insert_block,
    validate_perm, make_random_perm
)
from pair import assignment_to_perm
from order import combined_2opt_sweep, insertion_sweep


def repaired_pairing_hungarian(perm, X, pieces, inp_indices, out_indices):
    """
    Re-compute optimal pairing using intermediate activations from current ordering.

    For each block position k, we know the actual x_k (input to block k).
    For each candidate (inp_i, out_j) at position k, compute:
      delta = out_j(relu(inp_i(x_k)))
    The correct pair produces a calibrated residual; wrong pairs don't.

    Cost: for each position k, evaluate all possible (inp, out) pairs
    using the actual intermediate activation x_k, then run Hungarian
    on the combined cost matrix.
    """
    x = X.clone()
    n_blocks = 48
    inp_set = set(inp_indices)
    out_set = set(out_indices)

    # Get current ordering: which inp is at each position
    current_inp_at_pos = []  # inp piece idx at each block position
    current_out_at_pos = []
    for k in range(n_blocks):
        current_inp_at_pos.append(perm[k * 2])
        current_out_at_pos.append(perm[k * 2 + 1])

    # Build sequential index maps
    inp_to_seq = {idx: seq for seq, idx in enumerate(inp_indices)}
    out_to_seq = {idx: seq for seq, idx in enumerate(out_indices)}

    # Strategy: compute a GLOBAL pairing cost matrix using intermediate activations.
    # For each block position k, compute x_k using the current ordering.
    # At position k, evaluate all (inp_i, out_j) pairs on x_k.
    # Average cost across positions (weighted by position in the network).

    # First, collect intermediate activations at each position
    intermediates = [X.clone()]
    x = X.clone()
    for k in range(n_blocks):
        inp_p = pieces[perm[k * 2]]
        out_p = pieces[perm[k * 2 + 1]]
        h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
        delta = F.linear(h, out_p['weight'], out_p['bias'])
        x = x + delta
        intermediates.append(x.clone())

    # Build 48x48 pairing cost matrix.
    # For each (inp_i, out_j), evaluate the pair at a representative position.
    # Use the mean intermediate activation as representative input.
    # This is a compromise: we don't know which position each pair should be at,
    # but the mean gives a reasonable approximation.
    x_mean = torch.stack(intermediates[:n_blocks]).mean(dim=0)  # (N, 48)

    cost = torch.zeros(48, 48, device=X.device)
    for i_seq, inp_idx in enumerate(inp_indices):
        inp_p = pieces[inp_idx]
        h = F.relu(F.linear(x_mean, inp_p['weight'], inp_p['bias']))
        for j_seq, out_idx in enumerate(out_indices):
            out_p = pieces[out_idx]
            delta = F.linear(h, out_p['weight'], out_p['bias'])
            # Cost: combination of norm variance (stability) and
            # mean norm (correct pairs have calibrated norms)
            norms = delta.norm(dim=1)
            cv = norms.std() / (norms.mean() + 1e-8)
            cost[i_seq, j_seq] = cv.item()

    # Hungarian assignment
    row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
    new_assignment = list(zip(row_ind.tolist(), col_ind.tolist()))
    return new_assignment, cost


def repaired_pairing_positional(perm, X, pieces, inp_indices, out_indices, final_piece):
    """
    Position-aware re-pairing: for each block position k, find the best
    (inp, out) pair using the actual x_k at that position.

    This solves a JOINT assignment: assign 48 inp layers and 48 out layers
    to 48 positions. This is a 3D assignment problem (position x inp x out),
    which is NP-hard in general. We approximate by:
      1. For each position k, compute cost of all (inp, out) pairs at x_k
      2. For each (inp, out) pair, take its best-position cost
      3. Run Hungarian on this reduced 48x48 cost matrix
    """
    n_blocks = 48

    # Collect intermediates
    intermediates = []
    x = X.clone()
    intermediates.append(x.clone())
    for k in range(n_blocks):
        inp_p = pieces[perm[k * 2]]
        out_p = pieces[perm[k * 2 + 1]]
        h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
        delta = F.linear(h, out_p['weight'], out_p['bias'])
        x = x + delta
        intermediates.append(x.clone())

    final_w = final_piece['weight']  # (1, 48)

    # For each (inp, out) pair, find the position where it works best.
    # Cost at position k = how well the pair's residual contributes to prediction.
    cost_48x48 = torch.zeros(48, 48, device=X.device)

    for i_seq, inp_idx in enumerate(inp_indices):
        inp_p = pieces[inp_idx]
        for j_seq, out_idx in enumerate(out_indices):
            out_p = pieces[out_idx]

            # Evaluate this pair at multiple positions, take median cost
            position_costs = []
            for k in range(0, n_blocks, 4):  # sample every 4th position for speed
                x_k = intermediates[k]
                h = F.relu(F.linear(x_k, inp_p['weight'], inp_p['bias']))
                delta = F.linear(h, out_p['weight'], out_p['bias'])
                norms = delta.norm(dim=1)
                cv = norms.std() / (norms.mean() + 1e-8)
                position_costs.append(cv.item())

            cost_48x48[i_seq, j_seq] = np.median(position_costs)

    row_ind, col_ind = linear_sum_assignment(cost_48x48.cpu().numpy())
    new_assignment = list(zip(row_ind.tolist(), col_ind.tolist()))
    return new_assignment, cost_48x48


def build_perm_from_assignment(assignment, inp_indices, out_indices, final_idx,
                               old_perm):
    """
    Build a new permutation using the new pairing but preserving the old ordering.
    The ordering (sequence of inp layers) stays the same; out layers are reassigned.
    """
    pair_map = {inp_indices[i]: out_indices[j] for i, j in assignment}

    new_perm = list(old_perm)
    for k in range(48):
        inp_idx = old_perm[k * 2]
        new_out = pair_map[inp_idx]
        new_perm[k * 2 + 1] = new_out
    new_perm[96] = final_idx
    return new_perm


def count_pairing_changes(old_perm, new_perm):
    """Count how many out layers changed between old and new permutation."""
    changes = 0
    for k in range(48):
        if old_perm[k * 2 + 1] != new_perm[k * 2 + 1]:
            changes += 1
    return changes


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)
    final_piece = pieces[final_idx]

    evaluator = CachedEvaluator(X, y_pred, pieces, device)

    # Load initial pairing
    pairing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairing.json')
    with open(pairing_path) as f:
        pairing_data = json.load(f)
    assignment = [tuple(pair) for pair in pairing_data['assignment']]
    print(f"Initial pairing from {pairing_data['cost_function']}")

    # Start with best of a few random orderings
    best_perm = None
    best_init_mse = float('inf')
    for seed in range(20):
        random.seed(seed)
        order = list(range(48))
        random.shuffle(order)
        perm = assignment_to_perm(assignment, inp_indices, out_indices, final_idx, order)
        mse = compute_mse(X, y_pred, perm, pieces)
        if mse < best_init_mse:
            best_init_mse = mse
            best_perm = perm
    print(f"Best initial random ordering: MSE={best_init_mse:.4f}")

    # Iterative refinement loop
    max_outer_iters = 20
    perm = best_perm

    for outer in range(max_outer_iters):
        print(f"\n{'='*60}")
        print(f"=== Outer iteration {outer+1}/{max_outer_iters} ===")
        print(f"{'='*60}")

        # Phase A: Combined 2-opt + insertions to optimize ordering
        mse = evaluator.full_pass(perm)
        print(f"\nPhase A: Combined 2-opt (starting MSE={mse:.6f})")

        for round_num in range(30):
            t0 = time.time()
            perm, n_imp, mse = combined_2opt_sweep(evaluator, perm)
            elapsed = time.time() - t0
            print(f"  2-opt round {round_num+1:2d}: MSE={mse:.6f}, "
                  f"improvements={n_imp}, time={elapsed:.1f}s")
            if n_imp == 0:
                break
            if mse < 1e-10:
                break

        if mse > 1e-10:
            print(f"  Trying insertions...")
            for round_num in range(5):
                t0 = time.time()
                perm, n_imp, mse = insertion_sweep(evaluator, perm)
                elapsed = time.time() - t0
                print(f"  Insert round {round_num+1}: MSE={mse:.6f}, "
                      f"improvements={n_imp}, time={elapsed:.1f}s")
                if n_imp == 0:
                    break

        if mse < 1e-10:
            print(f"\nSOLVED!")
            break

        # Phase B: Re-pair using intermediate activations
        print(f"\nPhase B: Re-pairing with intermediate activations...")
        t0 = time.time()
        new_assignment, cost_matrix = repaired_pairing_hungarian(
            perm, X, pieces, inp_indices, out_indices
        )
        new_perm = build_perm_from_assignment(
            new_assignment, inp_indices, out_indices, final_idx, perm
        )
        n_changes = count_pairing_changes(perm, new_perm)
        new_mse = compute_mse(X, y_pred, new_perm, pieces)
        elapsed = time.time() - t0
        print(f"  Re-pairing: {n_changes} out layers changed, "
              f"MSE: {mse:.6f} -> {new_mse:.6f}  ({elapsed:.1f}s)")

        # Also try positional re-pairing
        t0 = time.time()
        pos_assignment, pos_cost = repaired_pairing_positional(
            perm, X, pieces, inp_indices, out_indices, final_piece
        )
        pos_perm = build_perm_from_assignment(
            pos_assignment, inp_indices, out_indices, final_idx, perm
        )
        pos_changes = count_pairing_changes(perm, pos_perm)
        pos_mse = compute_mse(X, y_pred, pos_perm, pieces)
        elapsed = time.time() - t0
        print(f"  Positional:  {pos_changes} out layers changed, "
              f"MSE: {mse:.6f} -> {pos_mse:.6f}  ({elapsed:.1f}s)")

        # Pick the best re-pairing
        if new_mse < pos_mse and new_mse < mse:
            perm = new_perm
            mse = new_mse
            print(f"  -> Using mean-activation re-pairing (MSE={mse:.6f})")
        elif pos_mse < mse:
            perm = pos_perm
            mse = pos_mse
            print(f"  -> Using positional re-pairing (MSE={mse:.6f})")
        else:
            print(f"  -> Re-pairing didn't help. Trying perturbation...")
            # Perturb: randomly swap a few pairings and re-optimize
            for perturb in range(5):
                trial = list(perm)
                n_swaps = random.randint(2, 8)
                positions = random.sample(range(48), n_swaps * 2)
                for s in range(0, len(positions), 2):
                    p1, p2 = positions[s], positions[s+1]
                    trial[p1*2+1], trial[p2*2+1] = trial[p2*2+1], trial[p1*2+1]
                trial_mse = compute_mse(X, y_pred, trial, pieces)
                if trial_mse < mse * 1.5:  # accept even if slightly worse
                    perm = trial
                    mse = trial_mse
                    print(f"  Perturbed ({n_swaps} swaps): MSE={mse:.6f}")
                    break

        if n_changes == 0 and pos_changes == 0:
            print(f"\nNo pairing changes. Pipeline converged at MSE={mse:.6f}")
            break

    # Final result
    print(f"\n{'='*60}")
    print(f"=== Final Result ===")
    print(f"{'='*60}")
    mse = compute_mse(X, y_pred, perm, pieces)
    print(f"Final MSE: {mse:.10f}")
    valid, msg = validate_perm(perm, inp_indices, out_indices, final_idx)
    print(f"Valid: {valid} ({msg})")

    if mse < 1e-10:
        print(f"\nSOLVED!")
        print(f"Permutation: {','.join(str(x) for x in perm)}")
    else:
        print(f"\nNot solved. Running diagnostics...")
        _, diag = diagnostic_pass(X, y_pred, perm, pieces)
        print(f"\nBlock |  inp  out | ratio")
        print(f"------+-----------+-------")
        for d in diag:
            flag = " <<<" if d['ratio'] > 0.5 else ""
            print(f"  {d['block']:2d}  | {d['inp_piece']:3d}  {d['out_piece']:3d} | "
                  f"{d['ratio']:.4f}{flag}")

    # Save
    result = {
        'mse': mse,
        'permutation': list(perm),
        'solved': mse < 1e-10,
    }
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == '__main__':
    main()
