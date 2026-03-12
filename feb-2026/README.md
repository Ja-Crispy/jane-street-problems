# Dropped a Neural Net — Jane Street Feb 2026 Puzzle (SOLVED)

Reconstructing a 48-block residual neural network from 97 shuffled weight/bias pieces.

**SHA-256 verified:** `093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4` ✓

## The Problem

[Puzzle link](https://huggingface.co/spaces/jane-street/droppedaneuralnet)

97 weight/bias files from a dismantled residual neural network. The architecture:

```
x = input (N×48)
for block k in [0..47]:
    x = x + out_k(relu(inp_k(x)))
pred = final(x)
```

**97 pieces**: 48 inp layers (96×48) + 48 out layers (48×96) + 1 final layer (1×48).
Find the correct ordering and pairing. Search space: 48! × 48! ≈ 10^122.

## Solution Approach

Full writeup: **[blog-post.md](blog-post.md)**

### MSE Trajectory
```
0.957 → 0.397 → 0.323 → 0.304 → 0.035 → 0.024 → 0.008 → 0.000
 v1      v4      v4      v5       v5      v7      v7      v7
```

### What Worked

**Iterated Local Search with Typed Perturbations** — the winning strategy:

1. Randomly shuffle groups of 4-13 pieces (not pairwise swaps)
2. Polish with combined 2-opt + insertion moves
3. When a new best is found, restart perturbation from there
4. Four perturbation types that navigate different parts of the search space:
   - `out` — shuffle out-pieces (changes pairings)
   - `inp` — shuffle inp-pieces (changes ordering)
   - `block` — shuffle entire blocks (changes order, preserves pairing)
   - `mixed` — shuffle inp and out independently

Solved in **22 perturbation trials**, ~40 minutes on RTX 3050 Laptop.

### What Didn't Work

- **Gumbel-Sinkhorn** — hits MSE ceiling ~0.3 (smooths landscape too aggressively)
- **Simulated annealing** — no improvement over 2-opt
- **Hungarian re-pairing from cost matrix** — 0 changes (already locally optimal)
- **Structural compatibility (Frobenius norm)** — not discriminative

## Project Structure

```
feb-2026/
├── evaluate.py      # Core: forward pass, CachedEvaluator, permutation moves
├── order.py         # 2-opt + insertion sweeps
├── solve_v7.py      # Winning solver (iterated perturbation, 4 types)
├── verify.py        # SHA-256 hash verification
├── result.json      # Final answer (MSE=0.0, permutation, hash)
├── blog-post.md     # Detailed writeup with solve trace
├── README.md        # This file
├── historical_data.csv
├── pieces/          # 97 weight/bias .pth files
└── archive/         # Earlier solver versions (v1-v6), analysis scripts
```

## Running

```bash
pip install torch numpy scipy pandas

# Verify the solution
python verify.py

# Re-solve from scratch (takes ~40 min)
python solve_v7.py
```

## References

- [Yi Wang's solution](https://wangyi.ai/blog/2026/02/16/solving-jane-street-dropped-neural-net/) — different endgame (combined 2-opt via diagonal valleys), complementary insights
- [Jane Street blog — "Can you reverse engineer our neural network?"](https://blog.janestreet.com/can-you-reverse-engineer-our-neural-network/) — related Feb 2025 puzzle
- Mena et al., 2018 — Gumbel-Sinkhorn Networks (differentiable permutation learning)
