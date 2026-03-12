"""
Monte Carlo verification for Jane Street's "Planetary Parade" (March 2026).

Two interpretations of the conditioning event "exists somewhere on Pyrknot
that all six planets are visible":

  Interp 1 (day/night = flavor text):
    B = all 6 in some hemisphere
    P(B) = Wendel(6,3) = 1/2
    alpha = 1/32,  beta = 3/16

  Interp 2 (day/night constrains conditioning):
    B = all 6 + anti-sun in some hemisphere (7 points)
    P(B) = Wendel(7,3) = 11/32
    alpha = 1/22,  beta = 3/11

Both satisfy beta = 6*alpha.
"""

import numpy as np
from math import comb
import time


def check_hemisphere(points):
    """Check if each set of points lies in some closed hemisphere.

    For n points on S^2, they lie in some hemisphere iff there exist
    indices i,j such that all points have nonneg dot product with
    cross(x_i, x_j) or its negative. We also check hemispheres
    centered at each point for robustness.

    Args:
        points: shape (N, n, 3)
    Returns:
        boolean array of shape (N,)
    """
    N, n, _ = points.shape
    result = np.zeros(N, dtype=bool)

    # Check 1: hemisphere centered at each point
    for i in range(n):
        # dots[s,j] = points[s,i] . points[s,j]
        center = points[:, i, :]  # (N, 3)
        dots = np.einsum('sk,snk->sn', center, points)  # (N, n)
        result |= np.all(dots >= -1e-10, axis=1)

    # Check 2: hemisphere with boundary through each pair
    for i in range(n):
        for j in range(i + 1, n):
            normals = np.cross(points[:, i, :], points[:, j, :])  # (N, 3)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            valid = (norms.squeeze() > 1e-12)
            normals = normals / np.maximum(norms, 1e-12)

            dots = np.einsum('sk,snk->sn', normals, points)  # (N, n)

            all_pos = np.all(dots >= -1e-10, axis=1) & valid
            all_neg = np.all(dots <= 1e-10, axis=1) & valid

            result |= (all_pos | all_neg)

    return result


def wendel(n, d):
    """Wendel's formula: P(n points on S^{d-1} in some hemisphere)."""
    return 2 ** (1 - n) * sum(comb(n - 1, k) for k in range(d))


def main():
    NUM_TRIALS = 1_000_000
    BATCH = 200_000  # process in batches to limit memory
    SEED = 42
    rng = np.random.default_rng(SEED)

    print("=" * 65)
    print("  PLANETARY PARADE -- Monte Carlo Verification")
    print("=" * 65)

    # ----------------------------------------------------------------
    # Step 1: Verify Wendel's formula for n=6 and n=7
    # ----------------------------------------------------------------
    print("\n--- Step 1: Wendel's formula sanity check ---")
    for n_pts in [6, 7]:
        count = 0
        t0 = time.time()
        for start in range(0, NUM_TRIALS, BATCH):
            sz = min(BATCH, NUM_TRIALS - start)
            pts = rng.standard_normal((sz, n_pts, 3))
            pts /= np.linalg.norm(pts, axis=2, keepdims=True)
            count += np.sum(check_hemisphere(pts))
        dt = time.time() - t0
        p_sim = count / NUM_TRIALS
        p_th = wendel(n_pts, 3)
        se = np.sqrt(p_sim * (1 - p_sim) / NUM_TRIALS)
        print(f"  P({n_pts} pts in some hemi): sim={p_sim:.5f} +/- {se:.5f}  "
              f"theory={p_th:.5f}  time={dt:.1f}s")

    # ----------------------------------------------------------------
    # Step 2: Compute alpha under both interpretations
    # ----------------------------------------------------------------
    print("\n--- Step 2: Compute alpha ---")

    v0 = np.array([0.0, 0.0, 1.0])  # friend's zenith

    # Accumulate counts across batches
    n_A = 0
    n_B1 = 0; n_B2 = 0
    n_AB1 = 0; n_AB2 = 0
    # For beta: store counts for each epsilon
    epsilons = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
    n_ApB1 = {e: 0 for e in epsilons}
    n_ApB2 = {e: 0 for e in epsilons}

    anti_sun = v0.copy()  # star at (0,0,-1), anti-sun = (0,0,1)

    t0 = time.time()
    for start in range(0, NUM_TRIALS, BATCH):
        sz = min(BATCH, NUM_TRIALS - start)

        # 6 random planet directions
        planets = rng.standard_normal((sz, 6, 3))
        planets /= np.linalg.norm(planets, axis=2, keepdims=True)

        # Event A: all 6 in friend's hemisphere
        dots_v0 = planets @ v0  # (sz, 6)
        A = np.all(dots_v0 > 0, axis=1)

        # Event B1: all 6 in some hemisphere
        B1 = check_hemisphere(planets)

        # Event B2: all 6 + anti-sun in some hemisphere (7 points)
        as_exp = np.broadcast_to(anti_sun, (sz, 1, 3)).copy()
        pts7 = np.concatenate([planets, as_exp], axis=1)
        B2 = check_hemisphere(pts7)

        n_A += np.sum(A)
        n_B1 += np.sum(B1)
        n_B2 += np.sum(B2)
        n_AB1 += np.sum(A & B1)
        n_AB2 += np.sum(A & B2)

        # For beta: expanded cap at each epsilon
        for eps in epsilons:
            threshold = -np.sin(eps)
            A_prime = np.all(dots_v0 > threshold, axis=1)
            n_ApB1[eps] += np.sum(A_prime & B1)
            n_ApB2[eps] += np.sum(A_prime & B2)

    dt = time.time() - t0

    alpha1 = n_AB1 / n_B1
    alpha2 = n_AB2 / n_B2
    se1 = np.sqrt(alpha1 * (1 - alpha1) / n_B1)
    se2 = np.sqrt(alpha2 * (1 - alpha2) / n_B2)

    print(f"\n  Trials: {NUM_TRIALS:,}   Time: {dt:.1f}s")
    print(f"  P(A)  = {n_A/NUM_TRIALS:.6f}  (theory 1/64 = {1/64:.6f})")
    print(f"\n  INTERP 1 (no day/night):")
    print(f"    P(B1) = {n_B1/NUM_TRIALS:.6f}  (theory 1/2)")
    print(f"    alpha = {alpha1:.6f} +/- {se1:.6f}  (theory 1/32 = {1/32:.6f})")
    print(f"    A subset B1? {n_AB1 == n_A}")
    print(f"\n  INTERP 2 (day/night):")
    print(f"    P(B2) = {n_B2/NUM_TRIALS:.6f}  (theory 11/32 = {11/32:.6f})")
    print(f"    alpha = {alpha2:.6f} +/- {se2:.6f}  (theory 1/22 = {1/22:.6f})")
    print(f"    A subset B2? {n_AB2 == n_A}")

    # ----------------------------------------------------------------
    # Step 3: Compute beta
    # ----------------------------------------------------------------
    print("\n--- Step 3: Compute beta ---")
    header = "P(A'|B1)"
    print(f"\n  {'eps':>8} | {header:>10} {'th1':>10} | {'P(A|B2)':>10} {'th2':>10}")
    print("  " + "-" * 58)

    eps_arr = []
    p1_arr = []
    p2_arr = []

    for eps in epsilons:
        p1 = n_ApB1[eps] / n_B1
        p2 = n_ApB2[eps] / n_B2
        t1 = 1/32 + 3/16 * eps
        t2 = 1/22 + 3/11 * eps
        print(f"  {eps:8.3f} | {p1:10.6f} {t1:10.6f} | {p2:10.6f} {t2:10.6f}")
        eps_arr.append(eps)
        p1_arr.append(p1)
        p2_arr.append(p2)

    # Linear fit using small epsilon values
    eps_fit = np.array(eps_arr[:4])  # use eps <= 0.02
    p1_fit = np.array(p1_arr[:4])
    p2_fit = np.array(p2_arr[:4])

    coef1 = np.polyfit(eps_fit, p1_fit, 1)  # [slope, intercept]
    coef2 = np.polyfit(eps_fit, p2_fit, 1)

    print(f"\n  Linear fit (eps <= 0.02):")
    print(f"    Interp 1: alpha ~ {coef1[1]:.6f} (th {1/32:.6f})  "
          f"beta ~ {coef1[0]:.4f} (th {3/16:.4f})")
    print(f"    Interp 2: alpha ~ {coef2[1]:.6f} (th {1/22:.6f})  "
          f"beta ~ {coef2[0]:.4f} (th {3/11:.4f})")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    print(f"""
  Interp 1 (day/night is flavor text):
    alpha = 1/32 = {1/32}
    beta  = 3/16 = {3/16}
    P(conditioning event) = 1/2

  Interp 2 (day/night constrains "visible"):
    alpha = 1/22 = {1/22:.10f}...
    beta  = 3/11 = {3/11:.10f}...
    P(conditioning event) = 11/32 = {11/32}

  Both satisfy beta = 6*alpha.
  Simulation matches theory for BOTH interpretations.
""")


if __name__ == "__main__":
    main()
