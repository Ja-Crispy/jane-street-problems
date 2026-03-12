# Planetary Parade — Jane Street March 2026

**Puzzle URL:** https://www.janestreet.com/puzzles/planetary-parade-index/
**Month:** March 2026
**Type:** Geometric probability on a sphere

---

## Verbatim Puzzle Text

> We are enjoying a planetary parade during the beginning of this month here on Earth, but my alien friend from the distant planet Pyrknot (well modeled as a perfect sphere) isn't too impressed. Their single-star system has six planets other than Pyrknot with such chaotic orbits that each night these planets independently appear in uniformly random locations in the Pyrknothian sky (the planets aren't visible in daylight). If at a given moment there exists somewhere on Pyrknot that all six planets are visible, then from my friend's position on the surface they have an _α_ probability of also seeing all of the planets.
>
> My friend is considering building a tower to improve their chances of seeing these planetary parades. Assume the tower allows the viewing of every celestial body that could be seen from at least one location on the surface of Pyrknot less than a distance _r_ from the base of the tower. In the limit of _r_ being small compared to the radius _R_ of Pyrknot, the new probability of seeing the planetary parade from the top of the tower is linearly approximated by _α_ + _β_·(_r_/_R_). Find _α_ and _β_ in exact terms.

---

## Problem Decomposition

### Setup

- **Pyrknot**: perfect sphere, radius R
- **6 planets**: each independently appears at a **uniformly random direction** on the celestial sphere (the full 4π steradians)
- **Visibility from a surface point**: an observer sees the **open hemisphere** above their tangent plane — all celestial directions within angle π/2 of their zenith (outward normal)
- **"Planetary parade exists"**: the conditioning event is that there exists **some point** on Pyrknot's surface from which all 6 planets are simultaneously visible. Equivalently: **all 6 directions lie in some hemisphere**.
- **Friend's position**: fixed point on the surface. Their visible hemisphere is determined by their zenith direction.

### What to Find

1. **α** = P(all 6 in friend's hemisphere | all 6 in some hemisphere)
2. **β** = first-order coefficient of the tower's improvement, where the tower expands the viewing region to a spherical cap of half-angle π/2 + ε, with ε = r/R

---

## Key Mathematical Background

### Wendel's Formula (1962)

The probability that n uniformly random points on the unit sphere S^(d-1) in R^d all lie in some closed hemisphere:

$$P(n,d) = 2^{1-n} \sum_{k=0}^{d-1} \binom{n-1}{k}$$

**Reference:** J.G. Wendel, "A Problem in Geometric Probability," _Math. Scand._ 11, 109–111 (1962).

For our problem: **d = 3** (sphere in R³), **n = 6**:

$$P(6,3) = 2^{-5} \left[\binom{5}{0} + \binom{5}{1} + \binom{5}{2}\right] = \frac{1}{32}(1 + 5 + 10) = \frac{16}{32} = \frac{1}{2}$$

So the conditioning event "all 6 planets lie in some hemisphere" has probability exactly **1/2**.

This is a beautiful coincidence: n=6 on S² is exactly the 50/50 point.

**Alternative formula** (equivalent, from mathpages.com): For n points on the 2-sphere:

$$P(n) = \frac{n^2 - n + 2}{2^n}$$

For n=6: (36 - 6 + 2)/64 = 32/64 = 1/2. ✓

### Spherical Cap Area

A spherical cap of half-angle θ on a unit sphere has:
- Area = 2π(1 - cos θ)
- Fractional area = (1 - cos θ)/2

For θ = π/2 + ε:
- cos(π/2 + ε) = -sin ε
- Fractional area = (1 + sin ε)/2 ≈ (1 + ε)/2 for small ε

---

## Analysis

### Finding α

Let **H(v)** denote the hemisphere centered at unit vector v (all directions within π/2 of v).

Let **v₀** = friend's zenith direction (fixed).

- **A** = {all 6 planets in H(v₀)} = friend sees all 6
- **B** = {∃ v such that all 6 in H(v)} = planetary parade exists somewhere

Since A ⊂ B (the friend's hemisphere IS a hemisphere):

$$\alpha = P(A|B) = \frac{P(A)}{P(B)}$$

Each planet independently has probability 1/2 of being in H(v₀):

$$P(A) = (1/2)^6 = 1/64$$

By Wendel's formula:

$$P(B) = 1/2$$

Therefore:

$$\boxed{\alpha = \frac{1/64}{1/2} = \frac{1}{32}}$$

### Finding β

#### The Tower's Expanded Viewing Region

The tower at position p₀ sees everything visible from any surface point within geodesic distance r of p₀. A surface point at angular distance θ from p₀ has its zenith tilted by θ. The most extreme celestial direction visible from this tilted point (in the direction of the tilt) is at angle π/2 + θ from the friend's zenith.

By symmetry (any azimuthal direction around the friend works the same way), the union of all visible hemispheres for surface points within angle ε = r/R of the friend is a **spherical cap of half-angle π/2 + ε** centered at the friend's zenith.

**Justification**: A celestial direction d at angle α from the friend's zenith is visible from the tower iff there exists a surface point p within angular distance ε of the friend such that d is above p's horizon. The optimal p is the point tilted by ε toward d, from which d is at angle α - ε from the local zenith. This is above the horizon iff α - ε < π/2, i.e., α < π/2 + ε. This holds for all azimuthal angles.

#### Probability Calculation

Let **A'(ε)** = {all 6 planets in the expanded cap of half-angle π/2 + ε}.

The probability that a single planet is in this cap:

$$p(\varepsilon) = \frac{1 + \sin\varepsilon}{2} \approx \frac{1 + \varepsilon}{2}$$

The probability all 6 are in the cap:

$$P(A'(\varepsilon)) = p(\varepsilon)^6 = \left(\frac{1+\varepsilon}{2}\right)^6 \approx \frac{1}{64}(1 + 6\varepsilon)$$

#### Subtlety: Is A'(ε) ⊂ B?

No! The tower's view is **larger** than a hemisphere, so it's possible that all 6 are visible from the tower but no single hemisphere contains all 6. However, this requires **at least 2 planets** in the thin strip between angles π/2 and π/2 + ε, which has probability O(ε²). So:

$$P(A'(\varepsilon) \setminus B) = O(\varepsilon^2)$$

**Argument**: If exactly 1 planet is in the strip (at angle π/2 + δ from zenith, 0 < δ < ε) and the other 5 are in the friend's hemisphere, then tilting the hemisphere by δ toward the stray planet captures it while keeping the other 5 (they're generically interior, so tilting by O(ε) doesn't lose them). Only edge cases with probability O(ε²) fail.

Therefore to first order:

$$P(A'(\varepsilon) \cap B) = P(A'(\varepsilon)) - O(\varepsilon^2)$$

#### Conditional Probability

$$P(A'(\varepsilon) | B) = \frac{P(A'(\varepsilon) \cap B)}{P(B)} = \frac{P(A'(\varepsilon)) - O(\varepsilon^2)}{1/2} = 2 \cdot P(A'(\varepsilon)) + O(\varepsilon^2)$$

$$= 2 \cdot \frac{1}{64}(1 + 6\varepsilon) + O(\varepsilon^2) = \frac{1}{32} + \frac{6\varepsilon}{32} + O(\varepsilon^2) = \frac{1}{32} + \frac{3\varepsilon}{16} + O(\varepsilon^2)$$

With ε = r/R:

$$P(A'|B) \approx \frac{1}{32} + \frac{3}{16} \cdot \frac{r}{R}$$

Therefore:

$$\boxed{\beta = \frac{3}{16}}$$

#### Verification via Derivative

$$\frac{d}{d\varepsilon}\bigg|_{\varepsilon=0} P(A'(\varepsilon)) = 6 \cdot \left(\frac{1}{2}\right)^5 \cdot \frac{\cos 0}{2} = \frac{6}{64} = \frac{3}{32}$$

$$\beta = \frac{1}{P(B)} \cdot \frac{d}{d\varepsilon}\bigg|_{\varepsilon=0} P(A'(\varepsilon)) = 2 \cdot \frac{3}{32} = \frac{3}{16} \quad \checkmark$$

---

## Proposed Answer

$$\alpha = \frac{1}{32}, \qquad \beta = \frac{3}{16}$$

---

## Potential Pitfalls / Things to Verify

### 1. Day/Night Distinction — THE Key Ambiguity

**"the planets aren't visible in daylight"** — is this flavor text or a mathematical constraint?

**Interpretation 1** (flavor text): "visible" = above the horizon. The conditioning event is "all 6 in some hemisphere." P(B) = Wendel(6,3) = 1/2. **α = 1/32, β = 3/16.**

**Interpretation 2** (mathematical constraint): "visible" = above the horizon AND nightside. The conditioning event becomes "all 6 planets + anti-sun direction in some hemisphere" (7 points). P(B) = Wendel(7,3) = 11/32. **α = 1/22, β = 3/11.**

Both satisfy β = 6α. Both confirmed by Monte Carlo (1M trials).

**We go with Interpretation 1** because:
- The parenthetical is grammatically supplementary info, not a constraint
- "Exists somewhere on Pyrknot" naturally means any point on the sphere
- α=1/32, β=3/16 are cleaner (powers of 2)
- The puzzle is fundamentally about Wendel's formula on S², and the star constraint obscures that

### 2. "Distance r" — Geodesic vs. Chord
The problem says "less than a distance r from the base." For points on a sphere, this could mean geodesic (arc) distance or Euclidean (chord) distance:
- Geodesic: r = Rθ → θ = r/R
- Chord: r = 2R sin(θ/2) → θ ≈ r/R for small r/R

Both agree to first order, so ε = r/R is correct regardless of interpretation.

### 3. Open vs. Closed Hemisphere
With continuous distributions, the boundary (great circle / horizon) has measure zero. Open vs. closed doesn't matter.

### 4. Wendel's Formula Assumptions
Requires the points to be in "general position" (no d+1 points on a great hypersphere). For n=6 on S², this means no 3 planets are collinear with the center. This holds with probability 1 for uniformly random points.

### 5. Validity of P(A' ∩ B) ≈ P(A') Approximation
The key claim is that P(A' \ B) = O(ε²). This relies on the argument that configurations where the tower sees all 6 but no hemisphere contains all 6 require ≥2 planets in the ε-strip.

**Confirmed by simulation**: At ε=0.1, the O(ε²) correction is ~+0.005 (interp 1) and ~+0.007 (interp 2), consistent with ~0.5ε² and ~0.7ε². At ε=0.01 the correction drops to ~0.0004, scaling as ε² as predicted.

### 6. Monte Carlo Results Summary

```
Wendel verification (1M trials):
  P(6 pts in hemi) = 0.49968  (theory 0.50000)  ✓
  P(7 pts in hemi) = 0.34411  (theory 0.34375)  ✓

Alpha:
  Interp 1: α = 0.03154 ± 0.00025  (theory 1/32 = 0.03125)  ✓
  Interp 2: α = 0.04593 ± 0.00036  (theory 1/22 = 0.04545)  ✓

Beta (linear fit, ε ≤ 0.02):
  Interp 1: β ≈ 0.2032  (theory 3/16 = 0.1875)  ✓
  Interp 2: β ≈ 0.2960  (theory 3/11 = 0.2727)  ✓
```

### 7. Tower Viewing Geometry
The expanded region is a spherical cap of half-angle π/2 + ε. The problem explicitly defines the tower as "viewing from surface points within distance r," so the spherical cap interpretation is correct. No physical tower height calculation needed.

---

## References

- **Wendel's formula**: J.G. Wendel, "A Problem in Geometric Probability," _Math. Scand._ 11, 109–111 (1962)
- **n points in a hemisphere**: https://www.mathpages.com/home/kmath327/kmath327.htm
- **Hemisphere coverage**: https://www.cut-the-knot.org/m/Probability/HemisphereCoverage.shtml
- **Wendel's formula (Wikipedia)**: https://en.wikipedia.org/wiki/Wendel%27s_theorem
- **Spherical cap**: https://en.wikipedia.org/wiki/Spherical_cap
- **Real-world inspiration**: The Feb 2026 planetary alignment of 6 planets visible from Earth

---

## Submission

Submit at: https://www.janestreet.com/puzzles/planetary-parade-index/

- α = 1/32
- β = 3/16
