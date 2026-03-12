"""
verify.py -- SHA-256 hash verification for the puzzle solution.

Expected hash: 093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4
Format: comma-separated integers, 97 values (permutation of 0-96)
"""

import hashlib
import json
import os

EXPECTED_HASH = "093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4"


def verify_permutation(perm):
    """
    Check if a permutation matches the expected SHA-256 hash.
    Returns (is_correct, computed_hash).
    """
    if len(perm) != 97 or set(perm) != set(range(97)):
        return False, "INVALID: not a permutation of 0-96"
    canonical = ','.join(str(x) for x in perm)
    h = hashlib.sha256(canonical.encode()).hexdigest()
    return h == EXPECTED_HASH, h


def main():
    result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result.json')

    if not os.path.exists(result_path):
        print("No result.json found. Run order.py first.")
        return

    with open(result_path) as f:
        result = json.load(f)

    perm = result['permutation']
    mse = result['mse']

    print(f"MSE: {mse:.10f}")
    print(f"Permutation: {','.join(str(x) for x in perm)}")

    is_correct, h = verify_permutation(perm)
    print(f"\nComputed hash: {h}")
    print(f"Expected hash: {EXPECTED_HASH}")
    print(f"\nResult: {'CORRECT!' if is_correct else 'INCORRECT'}")

    if is_correct:
        print("\nSubmission string:")
        print(','.join(str(x) for x in perm))


if __name__ == '__main__':
    main()
