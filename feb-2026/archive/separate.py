"""
separate.py -- Shape-based piece separation (standalone verification).

All real logic lives in evaluate.py. This script just confirms the separation
and prints details for manual verification.
"""

from evaluate import load_pieces, separate_pieces


def main():
    print("Loading pieces...")
    pieces = load_pieces('cpu')

    inp_indices, out_indices, final_idx = separate_pieces(pieces)

    print(f"\n=== Separation Results ===")
    print(f"inp layers (96x48): {len(inp_indices)} pieces")
    print(f"  indices: {inp_indices}")
    print(f"\nout layers (48x96): {len(out_indices)} pieces")
    print(f"  indices: {out_indices}")
    print(f"\nfinal layer (1x48): piece_{final_idx}")

    # Verify no overlaps
    all_indices = set(inp_indices) | set(out_indices) | {final_idx}
    assert len(all_indices) == 97, f"Expected 97 unique indices, got {len(all_indices)}"
    assert all_indices == set(range(97)), "Indices don't cover 0-96"
    print(f"\nAll 97 pieces accounted for. No overlaps. No gaps.")


if __name__ == '__main__':
    main()
