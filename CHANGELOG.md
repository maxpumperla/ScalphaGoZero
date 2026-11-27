# Changelog

## 1.2.0 — 2026-11-26

Modernization finale (Phases 0–10). Prefer this tag over 1.1.1 for the completed Storch-era line.

### Highlights

- **GTP legality (#41):** `addMove` rejects illegal board plays; `nextMove` no longer masks failed applies as a silent resign — logs, Pass fallback for the side to play, RESIGN only as last resort (or when the game is already over).
- **Pass discipline:** Eval/GTP/Demo never Pass while a stone play is legal; self-play gates Pass until ply ≥ max(size, points/2); `recommendedKomi` is 0.5 on ≤9×9; opening empty Pass–Pass discarded; Demo human games use `forEval` + small-board komi default.
- **Deferred (documented, not implemented):** GPU (#26), GTP scoring (#37), visualization (#38/#40), large 19×19 training / published weights.
- **Storch / LibTorch** sole ML backend; **Scala 3.6.4**; AGZ-aligned MCTS; eye-fill early-exit (#39) — carried from 1.1.1.
- Final smoke + config A rebench: [`performance/COMPARISON.md`](performance/COMPARISON.md).

### Phase history (modernization)

| Phase | Focus |
|------:|-------|
| 0 | Throughput + strength-proxy harness, CI |
| 1–2 | Unit + integration tests |
| 3–4 | Dependency bump, Scala 3 |
| 5–6 | Storch spike + migration off DL4J |
| 7 | AGZ fidelity (leaf / noise / temperature / value scale) |
| 8 | `doesMoveFillEye` early-exit (#39) |
| 9 | Intermediate release 1.1.1 + comparison rebench |
| 10 | GTP #41 fix + 1.2.0 finale; enhancements deferred |

## 1.1.1 — 2026-11-26

Release cut after modernization Phases 0–8 (throughput harness, tests, deps, Scala 3, Storch cutover, AGZ fidelity, eye early-exit). Superseded by **1.2.0** for the finale cut.

### Highlights

- **Storch / LibTorch** is the only ML backend (`PolicyValueModel`); DL4J/ND4J removed from the main classpath.
- **Scala 3.6.4** (required for `storch_core` TASTy).
- **AGZ-aligned MCTS:** network-value leaves by default, Dirichlet + temperature on self-play, tanh value ∈ [-1, 1], legal Pass in visit selection. See [`docs/agz-fidelity.md`](docs/agz-fidelity.md).
- **Eye fill:** orthogonal-first early-exit in `doesMoveFillEye` ([#39](https://github.com/barrybecker4/ScalphaGoZero/issues/39)).
- **Benchmarks:** non-interactive smoke / A / B harness; results in [`performance/benchmark-results.csv`](performance/benchmark-results.csv).

## 1.1.0 — 2026-11-26

Intermediate tag during Phase 7–8 work (AGZ fidelity + eye early-exit). Prefer **1.2.0** as the documented finale release.

## 1.0.1 and earlier

Pre-modernization line (Scala 2.12/2.13, DL4J). Historical GPU timings (2020) remain in [`performance/performance-results.csv`](performance/performance-results.csv).
