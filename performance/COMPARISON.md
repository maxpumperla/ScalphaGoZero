# Benchmark comparison (Phase 0 → 1.2.0)

**Machine for modernization rows:** macOS aarch64, 14 cores, CPU-only (Apple Silicon), Temurin JDK 25.  
**Harness:** [`benchmark-results.csv`](benchmark-results.csv) — 5×5 board, 2 residual blocks unless noted.

Historical 2020 Windows + GTX 1070 numbers in [`performance-results.csv`](performance-results.csv) are **not** comparable (different OS, GPU, DL4J stack, episode definitions).

## Smoke config (5 MCTS rounds, 2 episodes, 2 eval games)

| Milestone | Version | Sec/episode | Total s | Peak heap MB | Strength (challenger win rate) | Notes |
|-----------|---------|------------:|--------:|-------------:|-------------------------------:|-------|
| Phase 0 baseline | 1.0.1 / DL4J | 25.93 | 52.57 | 1360 | 0% (0/2) | `phase0-baseline` |
| Phase 3 deps | 1.0.1 / DL4J | 20.05 | 40.91 | 1378 | 50% (1/2) | |
| Phase 4 Scala 3.3 | 1.0.1 / DL4J | 35.75 | 72.16 | 1360 | 100% (2/2) | Noise-dominated n=2 |
| Phase 6 abstraction | 1.0.1 / DL4J | 15.57 | 31.77 | 1546 | 0% (0/2) | Still DL4J |
| Phase 6 Storch | 1.0.1 / Storch | **1.31** | **2.76** | **614** | 0% (0/2) | Cutover |
| Phase 7 AGZ | 1.0.1 / Storch | 0.33 | 0.78 | 170 | 50% (1/2) | Network leaf + noise |
| Phase 8 eye exit | 1.1.0 / Storch | 0.22 | 0.54 | 158 | 50% (1/2) | #39 |
| Phase 9 release | 1.1.1 / Storch | 0.29 | 0.72 | 166 | 50% (1/2) | `phase9-release-1.1.1` |
| Phase 10 finale | **1.2.0** / Storch | **0.22** | **0.53** | **158** | **50% (1/2)** | `phase10-finale-1.2.0` |

**Throughput takeaway:** vs Phase 0 smoke, Storch-era runs are roughly **~20–100×** faster per episode on this machine, with much lower peak heap. The jump is dominated by the DL4J → Storch cutover (and lighter leaf eval after Phase 7), not by #39/#41 alone.

**Strength takeaway:** smoke uses only 2 eval games — treat win rate as a harness check, not Elo. Prefer config **A** (10 games) for a slightly less noisy proxy.

## Config A (50 MCTS rounds, 20 episodes, 10 eval games)

| Milestone | Version | Sec/episode | Total s | Peak heap MB | Strength |
|-----------|---------|------------:|--------:|-------------:|---------:|
| Phase 0 | 1.0.1 / DL4J | 149.96 | 3004.48 | 1850 | 30% (3/10) |
| Phase 9 | 1.1.1 / Storch | 1.75 | 36.04 | 381 | 50% (5/10) |
| Phase 10 | **1.2.0** / Storch | **1.17** | **23.93** | **513** | **50% (5/10)** |

**Config A takeaway:** ~**128×** faster per episode and ~**125×** wall time vs Phase 0 on the same machine class; heap down ~3–5×. Strength 5/10 vs frozen checkpoint (vs 3/10 at Phase 0) — still a small-n proxy, not a ladder rating. Phase 10 matches Phase 9 strength; wall time improved on this run (variance expected).

## Config B (100 MCTS rounds, 50 episodes, 10 eval games)

| Milestone | Version | Sec/episode | Total s | Peak heap MB | Strength |
|-----------|---------|------------:|--------:|-------------:|---------:|
| Phase 9 (first B row) | **1.1.1** / Storch | 0.56 | 28.14 | 416 | 0% (0/10) |

No Phase 0 config B baseline exists. Phase 10 skipped a full B rebench (plan: only if smoke/A regress). The very low sec/episode vs config A may reflect shorter self-play games (Pass-heavy after AGZ move selection); treat as a throughput signal, not proof of stronger play. Strength 0/10 vs the frozen checkpoint under this budget remains a follow-on strength project, not a Phase 10 blocker.

## 2020 GPU archive (context only)

`performance-results.csv` shows ~145–161 s/episode on 5×5 with 100 MCTS rounds and a GTX 1070 under DL4J 1.0.0-beta — useful history, not a like-for-like delta vs the 2026 Mac CPU smoke harness.

Rows written after GPU batching append `evalBatchSize`, `parallelGames`, and `device` (`cpu` or `cuda`). Those rows are a new series: leaf batching and parallel games change the search, so they are not a continuation of the CPU-only timings above.
