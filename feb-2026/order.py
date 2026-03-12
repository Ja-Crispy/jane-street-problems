"""
order.py -- Combined 2-opt with multi-restart for block ordering.

Three moves for each pair (p1, p2):
  1. swap_order:   swap entire blocks (inp+out move together)
  2. swap_pairing: swap out layers only
  3. swap_both:    swap inp layers only (= order + pairing simultaneously)

Move 3 is the "diagonal move" that Yi found critical: individual axis-aligned
moves each increase loss, but their composition decreases it.

After 2-opt converges, runs insertion moves as fallback.

Uses CachedEvaluator for incremental evaluation (~33% avg savings).
"""

import torch
import json
import time
import random
import os

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    swap_order, swap_pairing, swap_both, insert_block,
    validate_perm
)
from pair import assignment_to_perm


def combined_2opt_sweep(evaluator, perm):
    """
    One full sweep of combined 2-opt over all (p1, p2) pairs.
    Returns (improved_perm, n_improvements, new_mse).
    """
    n_improvements = 0
    current = list(perm)
    current_mse = evaluator.current_mse

    for p1 in range(48):
        for p2 in range(p1 + 1, 48):
            from_block = p1  # both p1 and p2 change, recompute from p1

            # Try all three moves
            for move_fn, move_name in [
                (swap_order, 'order'),
                (swap_pairing, 'pairing'),
                (swap_both, 'both'),
            ]:
                trial = move_fn(current, p1, p2)
                trial_mse = evaluator.trial_pass(trial, from_block)

                if trial_mse < current_mse - 1e-10:
                    current = trial
                    current_mse = evaluator.accept_swap(trial, from_block)
                    n_improvements += 1
                    break  # accept first improvement, move to next pair

    return current, n_improvements, current_mse


def insertion_sweep(evaluator, perm):
    """
    One sweep of insertion moves: for each block, try moving it to every
    other position. Yi found insertions critical for the last few corrections.
    Returns (improved_perm, n_improvements, new_mse).
    """
    n_improvements = 0
    current = list(perm)
    current_mse = evaluator.current_mse

    for src in range(48):
        best_dst = None
        best_mse = current_mse

        for dst in range(48):
            if dst == src:
                continue
            trial = insert_block(current, src, dst)
            from_block = min(src, dst)
            trial_mse = evaluator.trial_pass(trial, from_block)

            if trial_mse < best_mse - 1e-10:
                best_mse = trial_mse
                best_dst = dst

        if best_dst is not None:
            current = insert_block(current, src, best_dst)
            from_block = min(src, best_dst)
            current_mse = evaluator.accept_swap(current, from_block)
            n_improvements += 1

    return current, n_improvements, current_mse


def solve(perm, evaluator, max_2opt_rounds=50, max_insert_rounds=10, verbose=True):
    """
    Full solve: combined 2-opt until convergence, then insertion sweeps.
    Returns (best_perm, best_mse).
    """
    mse = evaluator.full_pass(perm)
    if verbose:
        print(f"  Initial MSE: {mse:.6f}")

    # Phase 1: combined 2-opt
    for round_num in range(max_2opt_rounds):
        t0 = time.time()
        perm, n_imp, mse = combined_2opt_sweep(evaluator, perm)
        elapsed = time.time() - t0
        if verbose:
            print(f"  2-opt round {round_num+1:2d}: MSE={mse:.6f}, "
                  f"improvements={n_imp}, time={elapsed:.1f}s")
        if n_imp == 0:
            break
        if mse < 1e-10:
            break

    if mse < 1e-10:
        return perm, mse

    # Phase 2: insertion moves
    if verbose:
        print(f"  2-opt converged at MSE={mse:.6f}, trying insertions...")

    for round_num in range(max_insert_rounds):
        t0 = time.time()
        perm, n_imp, mse = insertion_sweep(evaluator, perm)
        elapsed = time.time() - t0
        if verbose:
            print(f"  Insert round {round_num+1:2d}: MSE={mse:.6f}, "
                  f"improvements={n_imp}, time={elapsed:.1f}s")
        if n_imp == 0:
            break
        if mse < 1e-10:
            break

    # Phase 3: alternate 2-opt and insertions if still not solved
    if mse > 1e-10:
        if verbose:
            print(f"  Alternating 2-opt + insertions...")
        for cycle in range(5):
            perm, n_2opt, mse = combined_2opt_sweep(evaluator, perm)
            perm, n_ins, mse = insertion_sweep(evaluator, perm)
            if verbose:
                print(f"  Cycle {cycle+1}: MSE={mse:.6f}, "
                      f"2opt={n_2opt}, insert={n_ins}")
            if n_2opt == 0 and n_ins == 0:
                break
            if mse < 1e-10:
                break

    return perm, mse


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)

    # Load pairing from pair.py output
    pairing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairing.json')
    with open(pairing_path) as f:
        pairing_data = json.load(f)
    assignment = [tuple(pair) for pair in pairing_data['assignment']]
    cost_fn_name = pairing_data['cost_function']
    print(f"Loaded pairing from {cost_fn_name} ({len(assignment)} pairs)")

    evaluator = CachedEvaluator(X, y_pred, pieces, device)

    # Multi-restart combined 2-opt
    n_restarts = 10
    best_perm = None
    best_mse = float('inf')

    print(f"\n{'='*60}")
    print(f"=== Multi-restart combined 2-opt ({n_restarts} restarts) ===")
    print(f"{'='*60}")

    for restart in range(n_restarts):
        print(f"\n--- Restart {restart+1}/{n_restarts} ---")

        # Random ordering with the fixed pairing
        random.seed(restart * 42 + 7)
        order = list(range(48))
        random.shuffle(order)
        perm = assignment_to_perm(assignment, inp_indices, out_indices, final_idx, order)

        perm, mse = solve(perm, evaluator, verbose=True)

        if mse < best_mse:
            best_mse = mse
            best_perm = list(perm)
            print(f"  ** New best: MSE={best_mse:.6f}")

        if best_mse < 1e-10:
            print(f"\n  SOLVED at restart {restart+1}!")
            break

    # Final report
    print(f"\n{'='*60}")
    print(f"=== Final Result ===")
    print(f"{'='*60}")
    print(f"Best MSE: {best_mse:.6f}")
    valid, msg = validate_perm(best_perm, inp_indices, out_indices, final_idx)
    print(f"Valid permutation: {valid} ({msg})")

    if best_mse < 1e-10:
        print(f"\nSOLVED! Permutation:")
        print(','.join(str(x) for x in best_perm))
    else:
        print(f"\nNot solved yet (MSE={best_mse:.6f})")
        # Run diagnostics on best result
        print(f"\nDiagnostics for best permutation:")
        mse_diag, diag = diagnostic_pass(X, y_pred, best_perm, pieces)
        ratios = [d['ratio'] for d in diag]
        print(f"  Ratio range: [{min(ratios):.4f}, {max(ratios):.4f}]")
        outliers = [d for d in diag if d['ratio'] > 0.5]
        if outliers:
            print(f"  High-ratio blocks ({len(outliers)}):")
            for d in outliers:
                print(f"    Block {d['block']}: inp={d['inp_piece']}, "
                      f"out={d['out_piece']}, ratio={d['ratio']:.4f}")

    # Save result
    result = {
        'mse': best_mse,
        'permutation': best_perm,
        'solved': best_mse < 1e-10,
    }
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nResult saved to {result_path}")


if __name__ == '__main__':
    main()
