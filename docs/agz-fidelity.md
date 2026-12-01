# AlphaGo Zero fidelity matrix

**Date:** 2026-11-26  
**Version:** 1.2.0  
**Stack:** Storch Dual ResNet + `ZeroAgent` MCTS  
**Reference:** Silver et al., *Mastering the game of Go without human knowledge* (Nature 2017) and common AlphaZero clarifications.

| Component | Paper / AGZ | ScalphaGoZero 1.2.0 | Status |
|-----------|-------------|---------------------|--------|
| Leaf evaluation | Network value head (no MC rollouts) | Network value by default; MC only if `useMcPlayout=true` | **Pass** |
| Value range | tanh ∈ [-1, 1], MSE vs game outcome | `tanh` head + MSE vs ±1 episode rewards | **Pass** |
| PUCT | \(Q + c_{\mathrm{puct}} P \frac{\sqrt{N}}{1+n}\) | Same form; constructor `c` default **2.0** | **Pass** (c not retuned) |
| Dirichlet at root | Mix ε·Dir(α) into root priors (self-play) | ε=0.25, α=`10/numMoves` on self-play agents | **Pass** |
| Temperature | τ=1 early, then τ→0 (argmax) | `temperatureMoves` then visit argmax; eval/GTP use 0 | **Pass** |
| Move from visits | π ∝ visits; legal Pass allowed | Self-play: Pass after ply ≥ max(size, points/2). Eval/GTP: **Pass only when no legal Play**. Equal visit/PUCT ties broken uniformly at random (not by encode index) | **Pass** (+ discipline) |
| Training target π | Visit counts at root | Softmax-normalized visit vector over `numMoves` | **Pass** |
| Value target z | ±1 (or draw 0) from game | ±1 from winner per collector | **Pass** |
| Weight sharing | One net for both colors | Shared `PolicyValueModel`; `Trainer` fits via black agent only | **Pass** (intended) |
| Input planes | 17 (8+8 liberty buckets + color) | **11** planes (4+4 liberties + komi pair + ko) | **Delta** (accepted) |
| History stack | Multiple past boards | Single position | **Delta** (accepted) |
| Dual ResNet | Residual tower + policy/value heads | 256-ch Dual ResNet in Storch | **Pass** |
| Loss mix | Policy CE + value MSE (+ often L2) | Soft CE + MSE, weights 1:1, no L2 | **Delta** (documented) |

## Self-play vs eval knobs

| Setting | Self-play (Demo / train bench) | GTP / strength eval |
|---------|--------------------------------|---------------------|
| `dirichletEpsilon` | 0.25 | 0 |
| `dirichletAlpha` | `10.0 / numMoves` | unused |
| `temperatureMoves` | `boardSize` | 0 |
| `temperature` | 1.0 | n/a (argmax) |
| `passOnlyIfNoLegalPlay` | false | **true** |
| `minPlyBeforePass` | `max(size, points/2)` | n/a |
| `useMcPlayout` | false | false |
| komi | `GameResult.recommendedKomi` (0.5 on ≤9×9) | Demo defaults to recommended; GTP `set_komi` / 6.5 |

**Pass discipline:** Eval/human/GTP never Pass while a stone play is legal (so a Pass-heavy net cannot dump the midgame). Self-play uses a ply gate so games can still end without filling every dame. Opening empty Pass–Pass episodes are abandoned. Demo human games use `forEval`.

## Rebench note

Version **1.2.0** comparison vs Phase 0 is in [`performance/COMPARISON.md`](../performance/COMPARISON.md) (smoke + configs A/B in `benchmark-results.csv`).
