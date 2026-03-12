"""
evaluate.py — Core module for Jane Street "Dropped a Neural Net" puzzle.

Forward pass: 48 residual blocks + 1 final linear layer.
    x = X
    for each block in order:
        x = x + out(relu(inp(x)))
    pred = final(x)

Permutation format: list of 97 piece indices.
    Even positions (0,2,...,94) = inp layers (weight shape 96x48)
    Odd positions  (1,3,...,95) = out layers (weight shape 48x96)
    Position 96 = final layer   (weight shape 1x48)

TARGET IS pred COLUMN, NOT true. The correctly assembled network produces pred.
"""

import torch
import torch.nn.functional as F
import pandas as pd
import os
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIECES_DIR = os.path.join(BASE_DIR, 'pieces')
DATA_PATH = os.path.join(BASE_DIR, 'historical_data.csv')


# -- Loading -------------------------------------------------------------------

def load_pieces(device='cpu'):
    """Load all 97 pieces. Returns dict {piece_idx: {weight: Tensor, bias: Tensor}}."""
    pieces = {}
    for i in range(97):
        p = torch.load(
            os.path.join(PIECES_DIR, f'piece_{i}.pth'),
            map_location=device, weights_only=True
        )
        pieces[i] = {k: v.to(device) for k, v in p.items()}
    return pieces


def load_data(device='cpu'):
    """Load historical data. Returns (X, y_pred) -- target is pred column."""
    df = pd.read_csv(DATA_PATH)
    X = torch.tensor(
        df[[f'measurement_{i}' for i in range(48)]].values,
        dtype=torch.float32
    ).to(device)
    y_pred = torch.tensor(df['pred'].values, dtype=torch.float32).to(device)
    return X, y_pred


# -- Shape-based separation ----------------------------------------------------

def separate_pieces(pieces):
    """
    Separate pieces by weight matrix shape.
    Returns (inp_indices, out_indices, final_idx) -- all sorted.
    """
    inp_indices = []
    out_indices = []
    final_idx = None
    for idx, p in pieces.items():
        shape = tuple(p['weight'].shape)
        if shape == (96, 48):
            inp_indices.append(idx)
        elif shape == (48, 96):
            out_indices.append(idx)
        elif shape == (1, 48):
            assert final_idx is None, f"Multiple final layers: {final_idx} and {idx}"
            final_idx = idx
        else:
            raise ValueError(f"Piece {idx} has unexpected shape {shape}")
    inp_indices.sort()
    out_indices.sort()
    assert len(inp_indices) == 48, f"Expected 48 inp layers, got {len(inp_indices)}"
    assert len(out_indices) == 48, f"Expected 48 out layers, got {len(out_indices)}"
    assert final_idx is not None, "No final layer found"
    return inp_indices, out_indices, final_idx


# -- Forward pass --------------------------------------------------------------

def forward_pass(X, permutation, pieces):
    """Run the full forward pass. Returns predictions tensor (N,)."""
    x = X.clone()
    for block in range(48):
        inp_p = pieces[permutation[block * 2]]
        out_p = pieces[permutation[block * 2 + 1]]
        h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
        delta = F.linear(h, out_p['weight'], out_p['bias'])
        x = x + delta
    final_p = pieces[permutation[96]]
    return F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)


def compute_mse(X, y_pred, permutation, pieces):
    """Compute MSE of a permutation against the pred column."""
    pred = forward_pass(X, permutation, pieces)
    return ((pred - y_pred) ** 2).mean().item()


def diagnostic_pass(X, y_pred, permutation, pieces):
    """
    Full forward pass with per-block diagnostics.
    Returns (mse, diagnostics) where diagnostics is a list of dicts:
        block, inp_piece, out_piece, x_norm, delta_norm, ratio
    Ratio = delta_norm / x_norm. In a well-ordered residual net, these should
    be roughly stable (~0.05-0.3), not growing or shrinking dramatically.
    A ratio of 10x while others are 0.1x means the block is misplaced.
    """
    x = X.clone()
    diagnostics = []
    for block in range(48):
        inp_idx = permutation[block * 2]
        out_idx = permutation[block * 2 + 1]
        inp_p = pieces[inp_idx]
        out_p = pieces[out_idx]

        h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
        delta = F.linear(h, out_p['weight'], out_p['bias'])

        x_norm = x.norm().item()
        delta_norm = delta.norm().item()
        diagnostics.append({
            'block': block,
            'inp_piece': inp_idx,
            'out_piece': out_idx,
            'x_norm': x_norm,
            'delta_norm': delta_norm,
            'ratio': delta_norm / x_norm if x_norm > 0 else float('inf'),
        })
        x = x + delta

    final_p = pieces[permutation[96]]
    pred = F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)
    mse = ((pred - y_pred) ** 2).mean().item()
    return mse, diagnostics


# -- Cached evaluator for incremental 2-opt -----------------------------------

class CachedEvaluator:
    """
    Evaluator that caches intermediate activations after each residual block.

    Usage:
        ev = CachedEvaluator(X, y_pred, pieces, device)
        mse = ev.full_pass(perm)                     # initial pass, populates cache
        mse = ev.trial_pass(perm, from_block=5)      # test swap, cache untouched
        mse = ev.accept_swap(perm, from_block=5)     # accept, update cache

    Memory: 49 tensors of (N, 48) float32 = ~88 MB for N=10000.
    """

    def __init__(self, X, y_pred, pieces, device='cpu'):
        self.X = X.to(device)
        self.y_pred = y_pred.to(device)
        self.pieces = pieces
        self.device = device
        self.intermediates = [None] * 49   # [0]=input, [k]=state after block k-1
        self.current_perm = None
        self.current_mse = None

    def full_pass(self, permutation):
        """Full forward pass. Populates cache and sets current_perm/mse."""
        self.current_perm = list(permutation)
        x = self.X.clone()
        self.intermediates[0] = x.clone()

        for block in range(48):
            inp_p = self.pieces[permutation[block * 2]]
            out_p = self.pieces[permutation[block * 2 + 1]]
            h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
            delta = F.linear(h, out_p['weight'], out_p['bias'])
            x = x + delta
            self.intermediates[block + 1] = x.clone()

        final_p = self.pieces[permutation[96]]
        pred = F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)
        self.current_mse = ((pred - self.y_pred) ** 2).mean().item()
        return self.current_mse

    def trial_pass(self, permutation, from_block):
        """Test a trial permutation from from_block onward. Cache unchanged."""
        x = self.intermediates[from_block].clone()
        for block in range(from_block, 48):
            inp_p = self.pieces[permutation[block * 2]]
            out_p = self.pieces[permutation[block * 2 + 1]]
            h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
            delta = F.linear(h, out_p['weight'], out_p['bias'])
            x = x + delta
        final_p = self.pieces[permutation[96]]
        pred = F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)
        return ((pred - self.y_pred) ** 2).mean().item()

    def accept_swap(self, permutation, from_block):
        """Accept a swap: update cache from from_block onward."""
        self.current_perm = list(permutation)
        x = self.intermediates[from_block].clone()
        for block in range(from_block, 48):
            inp_p = self.pieces[permutation[block * 2]]
            out_p = self.pieces[permutation[block * 2 + 1]]
            h = F.relu(F.linear(x, inp_p['weight'], inp_p['bias']))
            delta = F.linear(h, out_p['weight'], out_p['bias'])
            x = x + delta
            self.intermediates[block + 1] = x.clone()
        final_p = self.pieces[permutation[96]]
        pred = F.linear(x, final_p['weight'], final_p['bias']).squeeze(-1)
        self.current_mse = ((pred - self.y_pred) ** 2).mean().item()
        return self.current_mse


# -- Permutation manipulation (for combined 2-opt) ----------------------------

def swap_order(perm, p1, p2):
    """Swap entire blocks at positions p1 and p2 (inp AND out move together)."""
    new = list(perm)
    new[p1*2], new[p2*2] = new[p2*2], new[p1*2]
    new[p1*2+1], new[p2*2+1] = new[p2*2+1], new[p1*2+1]
    return new


def swap_pairing(perm, p1, p2):
    """Swap out layers between blocks at positions p1 and p2."""
    new = list(perm)
    new[p1*2+1], new[p2*2+1] = new[p2*2+1], new[p1*2+1]
    return new


def swap_both(perm, p1, p2):
    """Swap inp layers between positions p1 and p2 (= swap order + swap pairing)."""
    new = list(perm)
    new[p1*2], new[p2*2] = new[p2*2], new[p1*2]
    return new


def rotate_pairing_3(perm, p1, p2, p3, direction=0):
    """Cyclic rotation of out layers at 3 positions.
    direction=0: o1->p2, o2->p3, o3->p1
    direction=1: o1->p3, o3->p2, o2->p1
    """
    new = list(perm)
    if direction == 0:
        new[p1*2+1], new[p2*2+1], new[p3*2+1] = (
            perm[p3*2+1], perm[p1*2+1], perm[p2*2+1]
        )
    else:
        new[p1*2+1], new[p2*2+1], new[p3*2+1] = (
            perm[p2*2+1], perm[p3*2+1], perm[p1*2+1]
        )
    return new


def rotate_full_3(perm, p1, p2, p3, direction=0):
    """Cyclic rotation of entire blocks (inp+out) at 3 positions."""
    new = list(perm)
    if direction == 0:
        new[p1*2], new[p2*2], new[p3*2] = perm[p3*2], perm[p1*2], perm[p2*2]
        new[p1*2+1], new[p2*2+1], new[p3*2+1] = (
            perm[p3*2+1], perm[p1*2+1], perm[p2*2+1]
        )
    else:
        new[p1*2], new[p2*2], new[p3*2] = perm[p2*2], perm[p3*2], perm[p1*2]
        new[p1*2+1], new[p2*2+1], new[p3*2+1] = (
            perm[p2*2+1], perm[p3*2+1], perm[p1*2+1]
        )
    return new


def insert_block(perm, src, dst):
    """Remove block at position src and insert at position dst."""
    blocks = [(perm[i*2], perm[i*2+1]) for i in range(48)]
    block = blocks.pop(src)
    blocks.insert(dst, block)
    new = []
    for inp_idx, out_idx in blocks:
        new.extend([inp_idx, out_idx])
    new.append(perm[96])
    return new


# -- Utility -------------------------------------------------------------------

def make_random_perm(inp_indices, out_indices, final_idx, seed=None):
    """Create a random valid permutation for testing."""
    import random
    if seed is not None:
        random.seed(seed)
    shuffled_inp = list(inp_indices)
    shuffled_out = list(out_indices)
    random.shuffle(shuffled_inp)
    random.shuffle(shuffled_out)
    perm = []
    for i in range(48):
        perm.extend([shuffled_inp[i], shuffled_out[i]])
    perm.append(final_idx)
    return perm


def validate_perm(perm, inp_indices, out_indices, final_idx):
    """Check that a permutation is structurally valid."""
    if len(perm) != 97:
        return False, f"Length {len(perm)}, expected 97"
    if set(perm) != set(range(97)):
        return False, "Not a valid permutation of 0-96"
    inp_set = set(inp_indices)
    out_set = set(out_indices)
    for i in range(48):
        if perm[i*2] not in inp_set:
            return False, f"Position {i*2}: piece {perm[i*2]} is not an inp layer"
        if perm[i*2+1] not in out_set:
            return False, f"Position {i*2+1}: piece {perm[i*2+1]} is not an out layer"
    if perm[96] != final_idx:
        return False, f"Position 96: piece {perm[96]}, expected {final_idx}"
    return True, "Valid"


# -- Main: self-test -----------------------------------------------------------

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading pieces...")
    pieces = load_pieces(device)

    print("Loading data...")
    X, y_pred = load_data(device)
    print(f"  X: {X.shape}, y_pred: {y_pred.shape}")

    print("\nSeparating pieces by shape...")
    inp_indices, out_indices, final_idx = separate_pieces(pieces)
    print(f"  inp layers ({len(inp_indices)}): {inp_indices}")
    print(f"  out layers ({len(out_indices)}): {out_indices}")
    print(f"  final layer: piece_{final_idx}")

    # Random permutation
    perm = make_random_perm(inp_indices, out_indices, final_idx, seed=42)
    valid, msg = validate_perm(perm, inp_indices, out_indices, final_idx)
    print(f"\nRandom permutation valid: {valid} ({msg})")

    # Full pass with diagnostics
    print("\n=== Diagnostic pass ===")
    t0 = time.time()
    mse, diag = diagnostic_pass(X, y_pred, perm, pieces)
    t1 = time.time()
    print(f"MSE: {mse:.6f}  (time: {(t1-t0)*1000:.1f} ms)")

    print("\nBlock |  inp  out | x_norm    delta_norm  ratio")
    print("------+-----------+------------------------------")
    for d in diag:
        flag = " <<<" if d['ratio'] > 0.5 else ""
        print(f"  {d['block']:2d}  | {d['inp_piece']:3d}  {d['out_piece']:3d} | "
              f"{d['x_norm']:9.2f}  {d['delta_norm']:9.2f}  {d['ratio']:.4f}{flag}")

    # CachedEvaluator: correctness + timing
    print("\n=== CachedEvaluator test ===")
    ev = CachedEvaluator(X, y_pred, pieces, device)

    t0 = time.time()
    mse_full = ev.full_pass(perm)
    t_full = (time.time() - t0) * 1000

    # Trial: swap blocks 5 and 10
    trial = swap_order(perm, 5, 10)
    t0 = time.time()
    mse_trial = ev.trial_pass(trial, from_block=5)
    t_trial = (time.time() - t0) * 1000

    # Verify trial matches standalone full pass
    mse_verify = compute_mse(X, y_pred, trial, pieces)
    print(f"Full pass:       {mse_full:.6f}  ({t_full:.1f} ms)")
    print(f"Trial pass:      {mse_trial:.6f}  ({t_trial:.1f} ms, from block 5)")
    print(f"Verify (fresh):  {mse_verify:.6f}  (should match trial)")
    match = abs(mse_trial - mse_verify) < 1e-4
    print(f"Match: {'YES' if match else 'NO -- BUG!'}")
    if t_trial > 0:
        print(f"Speedup: {t_full/t_trial:.2f}x for swap at block 5")

    # Timing benchmark
    print("\n=== Timing benchmark (20 random perms) ===")
    import random
    random.seed(123)
    times = []
    for _ in range(20):
        p = make_random_perm(inp_indices, out_indices, final_idx)
        t0 = time.time()
        compute_mse(X, y_pred, p, pieces)
        times.append((time.time() - t0) * 1000)
    avg = sum(times) / len(times)
    print(f"Full pass: {avg:.1f} ms avg (min={min(times):.1f}, max={max(times):.1f})")
    print(f"Estimated 2-opt sweep (48*47/2*3 = {48*47//2*3} trials): "
          f"{48*47//2*3 * avg / 1000:.1f} sec at full cost")
    print(f"With incremental (~33% savings): ~{48*47//2*3 * avg * 0.67 / 1000:.1f} sec")
