"""
solve_v2.py -- Simulated annealing solver.

The core problem: ~9 wrong pairings create a local minimum at MSE ~0.35
that no sequence of 2-way swaps can escape. SA allows accepting worse
moves to traverse barriers between basins.

Move types:
  - swap_order, swap_pairing, swap_both (2-opt, from Yi)
  - rotate_pairing_3, rotate_full_3 (3-opt cyclic rotations)

After SA converges, polish with deterministic combined 2-opt + insertions.
"""

import torch
import math
import json
import time
import random
import os

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    swap_order, swap_pairing, swap_both,
    rotate_pairing_3, rotate_full_3,
    insert_block, validate_perm, make_random_perm
)
from pair import assignment_to_perm
from order import combined_2opt_sweep, insertion_sweep


def sa_solve(evaluator, perm, n_steps=50000, t_start=0.5, t_end=1e-5,
             verbose=True, log_every=1000):
    """
    Simulated annealing on the full permutation.

    At each step: pick a random move, evaluate, accept/reject based on
    Metropolis criterion: accept if delta < 0, else accept with prob exp(-delta/T).
    """
    current = list(perm)
    current_mse = evaluator.full_pass(current)
    best = list(current)
    best_mse = current_mse

    n_accepted = 0
    n_improved = 0
    n_3opt_accepted = 0

    # Temperature schedule: exponential decay
    alpha = (t_end / t_start) ** (1.0 / n_steps)

    t = t_start
    for step in range(n_steps):
        # Pick a random move
        move_type = random.random()

        if move_type < 0.30:
            # swap_order (30%)
            p1, p2 = random.sample(range(48), 2)
            trial = swap_order(current, p1, p2)
            from_block = min(p1, p2)
        elif move_type < 0.55:
            # swap_pairing (25%)
            p1, p2 = random.sample(range(48), 2)
            trial = swap_pairing(current, p1, p2)
            from_block = min(p1, p2)
        elif move_type < 0.75:
            # swap_both (20%)
            p1, p2 = random.sample(range(48), 2)
            trial = swap_both(current, p1, p2)
            from_block = min(p1, p2)
        elif move_type < 0.875:
            # rotate_pairing_3 (12.5%)
            p1, p2, p3 = sorted(random.sample(range(48), 3))
            direction = random.randint(0, 1)
            trial = rotate_pairing_3(current, p1, p2, p3, direction)
            from_block = p1
        else:
            # rotate_full_3 (12.5%)
            p1, p2, p3 = sorted(random.sample(range(48), 3))
            direction = random.randint(0, 1)
            trial = rotate_full_3(current, p1, p2, p3, direction)
            from_block = p1

        trial_mse = evaluator.trial_pass(trial, from_block)
        delta = trial_mse - current_mse

        # Metropolis criterion
        if delta < 0 or random.random() < math.exp(-delta / t):
            current = trial
            current_mse = evaluator.accept_swap(trial, from_block)
            n_accepted += 1

            if delta < 0:
                n_improved += 1
            if move_type >= 0.75:
                n_3opt_accepted += 1

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse

        t *= alpha

        if verbose and (step + 1) % log_every == 0:
            accept_rate = n_accepted / (step + 1)
            print(f"  Step {step+1:6d}/{n_steps}: MSE={current_mse:.6f} "
                  f"best={best_mse:.6f} T={t:.6f} "
                  f"accept={accept_rate:.2f} 3opt={n_3opt_accepted}")

        if best_mse < 1e-10:
            if verbose:
                print(f"  SOLVED at step {step+1}!")
            break

    return best, best_mse


def polish(evaluator, perm, verbose=True):
    """Deterministic polishing: combined 2-opt + insertions until convergence."""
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
            break

    if mse > 1e-10:
        for round_num in range(10):
            t0 = time.time()
            perm, n_imp, mse = insertion_sweep(evaluator, perm)
            elapsed = time.time() - t0
            if verbose:
                print(f"  Insert round {round_num+1}: MSE={mse:.6f}, "
                      f"improvements={n_imp}, time={elapsed:.1f}s")
            if n_imp == 0:
                break

    return perm, mse


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces and data...")
    pieces = load_pieces(device)
    X, y_pred = load_data(device)
    inp_indices, out_indices, final_idx = separate_pieces(pieces)

    evaluator = CachedEvaluator(X, y_pred, pieces, device)

    # Load initial pairing from pair.py
    pairing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pairing.json')
    with open(pairing_path) as f:
        pairing_data = json.load(f)
    assignment = [tuple(pair) for pair in pairing_data['assignment']]
    print(f"Initial pairing from {pairing_data['cost_function']}")

    # Find best initial ordering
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
    print(f"Best initial MSE: {best_init_mse:.4f}")

    # Quick 2-opt to get a reasonable starting point
    print("\n--- Quick 2-opt warmup ---")
    warmup_mse = evaluator.full_pass(best_init_perm)
    for _ in range(5):
        best_init_perm, n_imp, warmup_mse = combined_2opt_sweep(evaluator, best_init_perm)
        print(f"  2-opt: MSE={warmup_mse:.6f}, improvements={n_imp}")
        if n_imp == 0:
            break

    overall_best_perm = list(best_init_perm)
    overall_best_mse = warmup_mse

    # SA runs with different temperatures and restart strategies
    configs = [
        # (n_steps, t_start, t_end, description)
        (60000, 0.5, 1e-5, "hot start, long run"),
        (60000, 0.2, 1e-5, "warm start, long run"),
        (60000, 0.05, 1e-6, "cool start, fine-grained"),
        (40000, 1.0, 1e-4, "very hot, exploration"),
        (40000, 0.1, 1e-6, "medium, focused"),
    ]

    for run_idx, (n_steps, t_start, t_end, desc) in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"=== SA Run {run_idx+1}/{len(configs)}: {desc} ===")
        print(f"=== n_steps={n_steps}, T=[{t_start} -> {t_end}] ===")
        print(f"{'='*60}")

        # Start from best known solution
        perm, mse = sa_solve(
            evaluator, overall_best_perm,
            n_steps=n_steps, t_start=t_start, t_end=t_end,
            verbose=True, log_every=2000
        )

        print(f"\nSA finished: MSE={mse:.6f}")

        # Polish with deterministic 2-opt
        print("\n--- Polishing ---")
        perm, mse = polish(evaluator, perm, verbose=True)

        if mse < overall_best_mse:
            overall_best_mse = mse
            overall_best_perm = list(perm)
            print(f"  ** New overall best: MSE={overall_best_mse:.6f}")

        if overall_best_mse < 1e-10:
            break

    # Also try SA from fully random starts
    if overall_best_mse > 1e-10:
        print(f"\n{'='*60}")
        print(f"=== SA from random starts ===")
        print(f"{'='*60}")

        for restart in range(3):
            random_perm = make_random_perm(inp_indices, out_indices, final_idx,
                                           seed=restart + 100)
            print(f"\n--- Random restart {restart+1} ---")
            perm, mse = sa_solve(
                evaluator, random_perm,
                n_steps=80000, t_start=1.0, t_end=1e-5,
                verbose=True, log_every=5000
            )
            perm, mse = polish(evaluator, perm, verbose=True)

            if mse < overall_best_mse:
                overall_best_mse = mse
                overall_best_perm = list(perm)
                print(f"  ** New overall best: MSE={overall_best_mse:.6f}")

            if overall_best_mse < 1e-10:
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
        'permutation': list(overall_best_perm),
        'solved': overall_best_mse < 1e-10,
    }
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {result_path}")


if __name__ == '__main__':
    main()
