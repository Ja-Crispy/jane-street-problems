"""
analyze.py -- Deep structural analysis to identify wrong pairings.

Key insight: for a correctly paired block, its residual update HELPS the prediction.
For a wrongly paired block, its update HURTS (or helps less than expected).

Analysis 1: Block removal test
  - For each block k, compute MSE if block k contributes nothing (delta_k = 0)
  - If MSE_skip < MSE_current: block k is HARMFUL -> wrong pairing
  - If MSE_skip > MSE_current: block k is HELPFUL -> correct pairing

Analysis 2: Exhaustive out-piece search per block
  - For each block k, try all 48 possible out pieces
  - Find the out piece that gives the LOWEST MSE
  - If the best out piece is different from current, we found a wrong pairing

Analysis 3: Pairwise coupling analysis
  - For each pair (k1, k2), try all 4 out-piece configurations:
    current, swap, and two other assignments
  - Identifies pairs that are "entangled" (both wrong, need simultaneous fix)
"""

import torch
import torch.nn.functional as F
import json
import time
import os
import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import (
    load_pieces, load_data, separate_pieces,
    CachedEvaluator, compute_mse, diagnostic_pass,
    validate_perm
)


def trial_skip_block(evaluator, perm, skip_block):
    """MSE if block skip_block contributes nothing (delta_k = 0)."""
    x = evaluator.intermediates[skip_block].clone()
    for block in range(skip_block + 1, 48):
        inp_p = evaluator.pieces[perm[block * 2]]
        out_p = evaluator.pieces[perm[block * 2 + 1]]
        h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
        delta = F.linear(h, out_p['weight'], out_p['bias'])
        x = x + delta
    final_p = evaluator.pieces[perm[96]]
    pred = F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)
    return ((pred - evaluator.y_pred) ** 2).mean().item()


def block_removal_analysis(evaluator, perm):
    """
    For each block, compute MSE improvement/harm from skipping it.
    Returns sorted list of (block_idx, mse_skip, mse_delta) where
    mse_delta = mse_skip - mse_current (negative = block is harmful).
    """
    evaluator.full_pass(perm)
    current_mse = evaluator.current_mse

    results = []
    for k in range(48):
        mse_skip = trial_skip_block(evaluator, perm, k)
        delta = mse_skip - current_mse
        results.append({
            'block': k,
            'inp': perm[k * 2],
            'out': perm[k * 2 + 1],
            'mse_skip': mse_skip,
            'mse_delta': delta,
            'harmful': delta < -1e-6,
        })

    return results


def per_block_best_out(evaluator, perm, out_indices):
    """
    For each block k, find the out piece that gives lowest MSE.
    Returns list of (block_idx, current_out, best_out, current_mse, best_mse).
    """
    evaluator.full_pass(perm)
    current_mse = evaluator.current_mse

    results = []
    for k in range(48):
        current_out = perm[k * 2 + 1]
        best_out = current_out
        best_mse = current_mse

        for j in range(len(out_indices)):
            trial_perm = list(perm)
            trial_perm[k * 2 + 1] = out_indices[j]
            trial_mse = evaluator.trial_pass(trial_perm, from_block=k)

            if trial_mse < best_mse:
                best_mse = trial_mse
                best_out = out_indices[j]

        results.append({
            'block': k,
            'current_out': current_out,
            'best_out': best_out,
            'current_mse': current_mse,
            'best_mse': best_mse,
            'improvement': current_mse - best_mse,
            'changed': current_out != best_out,
        })

    return results


def per_block_best_inp(evaluator, perm, inp_indices):
    """
    For each block k, find the inp piece that gives lowest MSE.
    """
    evaluator.full_pass(perm)
    current_mse = evaluator.current_mse

    results = []
    for k in range(48):
        current_inp = perm[k * 2]
        best_inp = current_inp
        best_mse = current_mse

        for j in range(len(inp_indices)):
            trial_perm = list(perm)
            trial_perm[k * 2] = inp_indices[j]
            trial_mse = evaluator.trial_pass(trial_perm, from_block=k)

            if trial_mse < best_mse:
                best_mse = trial_mse
                best_inp = inp_indices[j]

        results.append({
            'block': k,
            'current_inp': current_inp,
            'best_inp': best_inp,
            'improvement': current_mse - best_mse,
            'changed': current_inp != best_inp,
        })

    return results


def multi_block_repairing(evaluator, perm, out_indices, target_blocks, verbose=True):
    """
    Exhaustively try all out-piece permutations among target_blocks.
    For k blocks, this is k! trials. Only feasible for k <= 8-10.

    target_blocks: list of block positions to re-pair
    """
    from itertools import permutations

    k = len(target_blocks)
    if k > 10:
        print(f"  Too many blocks ({k}), skipping exhaustive search")
        return perm, evaluator.current_mse

    current_outs = [perm[b * 2 + 1] for b in target_blocks]
    from_block = min(target_blocks)

    evaluator.full_pass(perm)
    best_mse = evaluator.current_mse
    best_assignment = list(current_outs)

    n_perms = 1
    for i in range(1, k + 1):
        n_perms *= i

    if verbose:
        print(f"  Trying {n_perms} permutations of {k} blocks: {target_blocks}")

    t0 = time.time()
    for idx, p in enumerate(permutations(range(k))):
        trial_perm = list(perm)
        for i, block_pos in enumerate(target_blocks):
            trial_perm[block_pos * 2 + 1] = current_outs[p[i]]

        trial_mse = evaluator.trial_pass(trial_perm, from_block=from_block)

        if trial_mse < best_mse - 1e-10:
            best_mse = trial_mse
            best_assignment = [current_outs[p[i]] for i in range(k)]

    elapsed = time.time() - t0

    if best_assignment != current_outs:
        new_perm = list(perm)
        for i, block_pos in enumerate(target_blocks):
            new_perm[block_pos * 2 + 1] = best_assignment[i]
        evaluator.full_pass(new_perm)
        if verbose:
            n_changed = sum(1 for a, b in zip(best_assignment, current_outs) if a != b)
            print(f"  Found improvement: {n_changed} changed, "
                  f"MSE {evaluator.current_mse:.6f} -> {best_mse:.6f} ({elapsed:.1f}s)")
        return new_perm, best_mse
    else:
        if verbose:
            print(f"  No improvement found ({elapsed:.1f}s)")
        return perm, evaluator.current_mse


def structural_compatibility(pieces, inp_indices, out_indices, device):
    """
    Compute structural compatibility scores between all (inp, out) pairs.
    Uses weight matrix properties that should distinguish correct from incorrect pairs.

    Returns 48x48 matrix where [i][j] = compatibility score for inp_i with out_j.
    Higher = more likely correct pair.
    """
    n = 48
    scores = np.zeros((n, n))

    for i in range(n):
        inp_W = pieces[inp_indices[i]]['weight']  # (96, 48)
        inp_B = pieces[inp_indices[i]]['bias']     # (96,)

        for j in range(n):
            out_W = pieces[out_indices[j]]['weight']  # (48, 96)
            out_B = pieces[out_indices[j]]['bias']     # (48,)

            # Composed linear map (ignoring ReLU and bias): out @ inp
            M = out_W @ inp_W  # (48, 48)

            # Score 1: Frobenius norm (smaller = smaller residual update)
            fro = torch.norm(M, 'fro').item()

            # Score 2: Nuclear norm (sum of singular values)
            nuc = torch.linalg.svdvals(M).sum().item()

            # Score 3: Spectral norm (largest singular value)
            spec = torch.linalg.svdvals(M)[0].item()

            # Score 4: Trace (diagonal dominance)
            tr = torch.trace(M).item()

            # Score 5: Bias alignment
            # For correct pair, out_B should relate to inp_B through the learned mapping
            bias_dot = (out_B * (out_W @ inp_B)).sum().item()

            # Combined score (negative = more compatible for matching)
            # Correct pairs tend to have SPECIFIC Frobenius norms, not just small ones
            scores[i, j] = -fro  # Try negative Frobenius as compatibility

    return scores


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

    perm = result_data['permutation']
    mse = evaluator.full_pass(perm)
    print(f"Current best MSE: {mse:.6f}")

    # ====================================================================
    # Analysis 1: Block removal
    # ====================================================================
    print(f"\n{'='*60}")
    print("=== Analysis 1: Block removal (which blocks are harmful?) ===")
    print(f"{'='*60}")

    t0 = time.time()
    removal_results = block_removal_analysis(evaluator, perm)
    print(f"Completed in {time.time()-t0:.1f}s\n")

    # Sort by MSE delta (most harmful first)
    removal_results.sort(key=lambda x: x['mse_delta'])

    print(f"{'Block':>5} {'Inp':>4} {'Out':>4} {'MSE_skip':>10} {'Delta':>10} {'Status'}")
    print("-" * 55)
    harmful_blocks = []
    for r in removal_results:
        status = "HARMFUL" if r['harmful'] else "helpful"
        flag = " <<<" if r['harmful'] else ""
        print(f"  {r['block']:3d}  {r['inp']:3d}  {r['out']:3d}  "
              f"{r['mse_skip']:10.6f}  {r['mse_delta']:+10.6f}  {status}{flag}")
        if r['harmful']:
            harmful_blocks.append(r['block'])

    print(f"\nHarmful blocks: {harmful_blocks}")
    print(f"Total: {len(harmful_blocks)} harmful out of 48")

    # ====================================================================
    # Analysis 2: Best out piece per block
    # ====================================================================
    print(f"\n{'='*60}")
    print("=== Analysis 2: Best out piece per block ===")
    print(f"{'='*60}")

    t0 = time.time()
    out_results = per_block_best_out(evaluator, perm, out_indices)
    print(f"Completed in {time.time()-t0:.1f}s\n")

    changed_blocks = []
    for r in out_results:
        if r['changed']:
            changed_blocks.append(r['block'])
            print(f"  Block {r['block']:2d}: out {r['current_out']:2d} -> {r['best_out']:2d} "
                  f"(improves by {r['improvement']:.6f})")

    if not changed_blocks:
        print("  No single out-piece swap improves MSE (consistent with 2-opt convergence)")

    # ====================================================================
    # Analysis 2b: Best inp piece per block
    # ====================================================================
    print(f"\n{'='*60}")
    print("=== Analysis 2b: Best inp piece per block ===")
    print(f"{'='*60}")

    t0 = time.time()
    inp_results = per_block_best_inp(evaluator, perm, inp_indices)
    print(f"Completed in {time.time()-t0:.1f}s\n")

    changed_inp_blocks = []
    for r in inp_results:
        if r['changed']:
            changed_inp_blocks.append(r['block'])
            print(f"  Block {r['block']:2d}: inp {r['current_inp']:2d} -> {r['best_inp']:2d} "
                  f"(improves by {r['improvement']:.6f})")

    if not changed_inp_blocks:
        print("  No single inp-piece swap improves MSE")

    # ====================================================================
    # Analysis 3: Multi-block exhaustive re-pairing of harmful blocks
    # ====================================================================
    if harmful_blocks:
        print(f"\n{'='*60}")
        print("=== Analysis 3: Multi-block re-pairing of harmful blocks ===")
        print(f"{'='*60}")

        # Try subsets of harmful blocks
        if len(harmful_blocks) <= 10:
            print(f"\nTrying all {len(harmful_blocks)} harmful blocks together:")
            perm, mse = multi_block_repairing(
                evaluator, perm, out_indices, harmful_blocks, verbose=True
            )

        # Also try pairs and triples of harmful blocks
        if len(harmful_blocks) >= 2:
            from itertools import combinations
            print(f"\nTrying all pairs of harmful blocks:")
            for pair in combinations(harmful_blocks, 2):
                perm, mse = multi_block_repairing(
                    evaluator, perm, out_indices, list(pair), verbose=True
                )

        if len(harmful_blocks) >= 3 and len(harmful_blocks) <= 15:
            print(f"\nTrying all triples of harmful blocks:")
            for triple in combinations(harmful_blocks, 3):
                new_perm, new_mse = multi_block_repairing(
                    evaluator, perm, out_indices, list(triple), verbose=True
                )
                if new_mse < mse:
                    perm = new_perm
                    mse = new_mse

    # ====================================================================
    # Analysis 4: Try expanding to include neighbors of harmful blocks
    # ====================================================================
    if harmful_blocks:
        print(f"\n{'='*60}")
        print("=== Analysis 4: Harmful blocks + their neighbors ===")
        print(f"{'='*60}")

        # For each harmful block, include adjacent blocks (they might have
        # the "correct" out piece that should go to the harmful block)
        expanded = set(harmful_blocks)
        for b in harmful_blocks:
            if b > 0:
                expanded.add(b - 1)
            if b < 47:
                expanded.add(b + 1)

        expanded = sorted(expanded)
        print(f"Expanded set ({len(expanded)} blocks): {expanded}")

        if len(expanded) <= 10:
            perm, mse = multi_block_repairing(
                evaluator, perm, out_indices, expanded, verbose=True
            )
        else:
            print(f"  Too many blocks for exhaustive search, trying windows...")
            # Try sliding windows of size 5-8 over the harmful blocks
            for start in range(0, len(expanded), 3):
                window = expanded[start:start + 7]
                if len(window) >= 3:
                    perm, mse = multi_block_repairing(
                        evaluator, perm, out_indices, window, verbose=True
                    )

    # ====================================================================
    # Analysis 5: Structural compatibility matrix
    # ====================================================================
    print(f"\n{'='*60}")
    print("=== Analysis 5: Structural compatibility ===")
    print(f"{'='*60}")

    scores = structural_compatibility(pieces, inp_indices, out_indices, device)

    # For each position, check if current pairing ranks highly by structural score
    inp_to_seq = {idx: seq for seq, idx in enumerate(inp_indices)}
    out_to_seq = {idx: seq for seq, idx in enumerate(out_indices)}

    print(f"\n{'Block':>5} {'Inp':>4} {'Out':>4} {'Score':>10} {'Rank':>5} {'Top1_out':>8} {'Top1_score':>10}")
    print("-" * 65)
    suspicious = []
    for k in range(48):
        inp_seq = inp_to_seq[perm[k * 2]]
        out_seq = out_to_seq[perm[k * 2 + 1]]

        current_score = scores[inp_seq, out_seq]

        # Rank of current out piece among all out pieces for this inp
        row = scores[inp_seq, :]
        rank = (row > current_score).sum() + 1  # 1-based

        best_j = np.argmax(row)
        best_score = row[best_j]

        is_suspicious = rank > 5
        flag = " <<<" if is_suspicious else ""
        print(f"  {k:3d}  {perm[k*2]:3d}  {perm[k*2+1]:3d}  "
              f"{current_score:10.4f}  {rank:4d}  "
              f"out_{out_indices[best_j]:2d}  {best_score:10.4f}{flag}")

        if is_suspicious:
            suspicious.append(k)

    if suspicious:
        print(f"\nStructurally suspicious blocks (rank > 5): {suspicious}")

    # ====================================================================
    # Summary
    # ====================================================================
    print(f"\n{'='*60}")
    print("=== Summary ===")
    print(f"{'='*60}")
    print(f"Current MSE: {mse:.6f}")
    print(f"Harmful blocks (removal helps): {harmful_blocks}")
    if suspicious:
        print(f"Structurally suspicious: {suspicious}")

    # Cross-reference: blocks that are both harmful AND structurally suspicious
    both = sorted(set(harmful_blocks) & set(suspicious)) if suspicious else []
    if both:
        print(f"Both harmful AND suspicious: {both}")

    # Save analysis
    analysis = {
        'mse': mse,
        'harmful_blocks': harmful_blocks,
        'suspicious_blocks': suspicious if suspicious else [],
        'perm': list(perm),
    }
    analysis_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis.json')
    with open(analysis_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nSaved to {analysis_path}")


if __name__ == '__main__':
    main()
