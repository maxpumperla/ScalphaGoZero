# Eval win-rate CLI

**Date:** 2026-12-02  
**Status:** Approved for implementation after user review of this spec

## Goal

Add a small non-interactive `eval` command that plays a frozen challenger checkpoint against a frozen opponent and prints win rate — so overnight `_trained` weights can be compared to the Nov 28 seed without guessing from Sabaki.

## Non-goals

- No CSV / performance history append
- No training, checkpoint writes, or model mutation
- No Sabaki/GTP changes
- No full-game integration test in CI (too slow / native-heavy)

## Defaults (option B)

| Flag | Default |
|------|---------|
| `--challenger` | `models/model_size_9_layers_3_trained.storch` |
| `--opponent` | `models/model_size_9_layers_3.storch` |
| `--games` | `20` |
| `--rounds` | `50` (MCTS sims per move) |
| `--board-size` | `9` |
| `--blocks` | `3` (informational / future create; both paths must exist) |
| `--seed` | `1` |

## CLI

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero eval"
# optional overrides:
#   --challenger PATH --opponent PATH --games N --rounds N
#   --board-size N --blocks N --seed N
```

Unknown flags or missing required values → fail fast with a clear message (same style as `TrainConfigParser`).

## Behavior

1. `ScalphaGoZero` gains an `eval` mode alongside `gtp` / `benchmark` / `train`.
2. `EvalConfig` + `EvalConfigParser` under `app/config/` mirror the `train` config pattern.
3. `EvalRunner`:
   - Requires both challenger and opponent paths to exist; otherwise print error and `sys.exit(1)`.
   - Loads both via `PolicyValueModels.load` (Storch).
   - Calls existing `StrengthProxy.evaluate` (eval agents, alternating colors, recommended komi).
   - Prints per-game progress lines (StrengthProxy already does) plus a final summary:
     `challengerWins/games` and win rate percent.
4. Stdout only. Exit `0` after a completed match series; exit `1` on config/load errors. Win rate does not affect exit code.

## Testing

- Unit tests for `EvalConfigParser` (defaults, overrides, unknown flag, missing value) — parallel to `TrainConfigParserTest`.
- Do not add a SlowTest that runs 20 real 9×9 games in CI.

## Docs

- Short mention in `README.md` (near overnight / benchmarks).
- Short “Morning: measure strength” note in `docs/overnight-training.md` with the default command.

## Files (expected)

| Path | Change |
|------|--------|
| `app/ScalphaGoZero.scala` | Dispatch `eval` |
| `app/config/EvalConfig.scala` | Case class defaults |
| `app/config/EvalConfigParser.scala` | Flag parsing |
| `app/EvalRunner.scala` | Load + StrengthProxy + summary |
| `test/.../EvalConfigParserTest.scala` | Parser tests |
| `README.md`, `docs/overnight-training.md` | Usage |

Reuse `StrengthProxy` / `StrengthProxyResult` as-is; do not duplicate match logic.
