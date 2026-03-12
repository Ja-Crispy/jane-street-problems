---
title: "the 50/50 coincidence"
date: 2026-03-09
tags: ["jane-street", "probability", "geometry", "puzzles"]
summary: "six random planets on an alien sky land in a hemisphere exactly half the time, and that's all you need to solve jane street's march puzzle."
---

jane street's [march 2026 puzzle](https://www.janestreet.com/puzzles/planetary-parade-index/) puts you on pyrknot, a spherical planet with six other planets in chaotic orbits. each night the six appear at uniformly random positions in the sky. your friend stands on the surface, sees the hemisphere above their horizon, and wonders: if a planetary parade exists *somewhere* on pyrknot (all six visible from one spot), what's the chance they see it too?

that's **alpha**. then they build a tower that extends their view to a spherical cap of half-angle pi/2 + epsilon (where epsilon = r/R). find the linear correction **beta**.

## wendel's formula

the conditioning event — "all six in some hemisphere" — is a classical problem. wendel solved it in 1962:

$$P(n,d) = 2^{1-n} \sum_{k=0}^{d-1} \binom{n-1}{k}$$

for 6 points on S² (d=3):

$$P(6,3) = \frac{1+5+10}{32} = \frac{1}{2}$$

exactly one half. six random points on a sphere have a coin-flip chance of fitting in some hemisphere. n=6 on S² is *precisely* the 50/50 point.

![wendel's formula on S², with n=6 highlighted as the exact 1/2 crossing](/blog/images/planetary-parade/wendel-plot.png)

## finding alpha

each planet has a 1/2 chance of landing in the friend's hemisphere. all six: (1/2)^6 = 1/64. the friend's hemisphere *is* a hemisphere, so seeing all six implies the parade exists. straightforward conditional probability:

$$\alpha = \frac{1/64}{1/2} = \frac{1}{32}$$

## finding beta

the tower sees everything visible from any surface point within geodesic distance r. a point tilted by angle theta from the friend has its horizon tilted by theta. taking the union over all azimuths, the tower's view is a spherical cap of half-angle pi/2 + epsilon centered at the friend's zenith.

![cross-section showing the friend's hemisphere (green) and the tower's expanded cap (blue)](/blog/images/planetary-parade/tower-geometry.png)

probability a single planet lands in the expanded cap:

$$p(\varepsilon) = \frac{1 + \sin\varepsilon}{2} \approx \frac{1 + \varepsilon}{2}$$

all six:

$$P(A'(\varepsilon)) = \left(\frac{1+\varepsilon}{2}\right)^6 \approx \frac{1}{64}(1 + 6\varepsilon)$$

the expanded cap is bigger than a hemisphere, so "all 6 in cap" doesn't strictly imply "all 6 in some hemisphere." but the failure cases need at least 2 planets in the thin epsilon-strip below the horizon — that's O(epsilon²), doesn't touch the linear term.

$$\beta = \frac{1}{P(B)} \cdot \frac{d}{d\varepsilon}\bigg|_0 p(\varepsilon)^6 = 2 \cdot 6 \cdot \left(\frac{1}{2}\right)^5 \cdot \frac{1}{2} = \frac{3}{16}$$

both answers satisfy beta = 6 * alpha. each planet contributes one channel of improvement from the tower.

## the day/night rabbit hole

the puzzle says "the planets aren't visible in daylight." we spent a while on whether this changes the conditioning event.

if "visible" requires nightside, you're conditioning on 7 directions (6 planets + anti-sun) fitting in some hemisphere. wendel gives P(7,3) = 11/32, and the answers shift to alpha = 1/22, beta = 3/11.

we don't think this is the intended reading. the parenthetical is explaining *why* the friend observes at night, not adding a seventh geometric constraint. and 1/32, 3/16 are cleaner.

## monte carlo

we ran 1M trials to confirm both interpretations. everything lines up.

| | simulation | theory |
|---|---|---|
| P(6 pts in hemisphere) | 0.4997 | 1/2 |
| P(7 pts in hemisphere) | 0.3441 | 11/32 |
| **alpha (interp 1)** | **0.0315** | **1/32** |
| **alpha (interp 2)** | **0.0459** | **1/22** |

beta fitted from small-epsilon samples also matches both theories. the O(epsilon²) correction is positive (~0.5 * epsilon²), visible at epsilon = 0.1 but negligible for the linear approximation.

<!-- MEME: [the two interpretations spider-man pointing meme — "1/32" pointing at "1/22", both confirmed by simulation] -->

## answer

$$\alpha = \frac{1}{32}, \qquad \beta = \frac{3}{16}$$

*[simulation code](https://github.com/TODO) for the monte carlo verification.*
