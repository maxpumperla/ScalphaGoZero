---
name: Eval win-rate CLI
overview: Add an `eval` CLI mode that loads frozen `_trained` vs seed checkpoints, runs StrengthProxy (20 games @ 50 MCTS by default), and prints win rate to stdout — with parser unit tests and short docs.
todos:
  - id: task-1-parser
    content: TDD EvalConfig + EvalConfigParser + unit tests
    status: pending
  - id: task-2-runner
    content: EvalRunner + ScalphaGoZero eval dispatch
    status: pending
  - id: task-3-docs
    content: README + overnight-training.md usage
    status: pending
  - id: task-4-verify
    content: Run parser tests; optional 2-game smoke
    status: pending
isProject: false
---

# Eval Win-Rate CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Spec: [docs/superpowers/specs/2026-12-02-eval-win-rate-cli-design.md](docs/superpowers/specs/2026-12-02-eval-win-rate-cli-design.md). Also save a copy of this plan to `docs/superpowers/plans/2026-12-02-eval-win-rate-cli.md` when implementing.

**Goal:** Add `ScalphaGoZero eval` so `_trained` can be measured against the Nov 28 seed via printed win rate.

**Architecture:** Mirror the `train` stack: `EvalConfig` + `EvalConfigParser` + `EvalRunner`, dispatch from `ScalphaGoZero`. Reuse `StrengthProxy.evaluate` unchanged; no CSV, no training.

**Tech Stack:** Scala 3.6.4, existing Storch `PolicyValueModels`, Scalatest FunSpec for parser tests.

## Global Constraints

- Defaults: challenger=`models/model_size_9_layers_3_trained.storch`, opponent=`models/model_size_9_layers_3.storch`, games=20, rounds=50, board-size=9, blocks=3, seed=1
- Stdout only; exit 1 on missing paths / bad flags; win rate does not affect exit code
- No SlowTest / full-game CI; no CSV; no GTP changes

```mermaid
flowchart LR
  CLI["ScalphaGoZero eval"] --> Parser[EvalConfigParser]
  Parser --> Runner[EvalRunner]
  Runner --> LoadA["load challenger"]
  Runner --> LoadB["load opponent"]
  LoadA --> SP[StrengthProxy.evaluate]
  LoadB --> SP
  SP --> Out["stdout win rate"]
```

## File map

| File | Role |
|------|------|
| Create [EvalConfig.scala](src/main/scala/org/deeplearning4j/scalphagozero/app/config/EvalConfig.scala) | Defaults case class |
| Create [EvalConfigParser.scala](src/main/scala/org/deeplearning4j/scalphagozero/app/config/EvalConfigParser.scala) | Flag parse (train style) |
| Create [EvalConfigParserTest.scala](src/test/scala/org/deeplearning4j/scalphagozero/app/config/EvalConfigParserTest.scala) | Parser unit tests |
| Create [EvalRunner.scala](src/main/scala/org/deeplearning4j/scalphagozero/app/EvalRunner.scala) | Load both models + StrengthProxy + summary |
| Modify [ScalphaGoZero.scala](src/main/scala/org/deeplearning4j/scalphagozero/app/ScalphaGoZero.scala) | `case "eval" => EvalRunner.run(...)` |
| Modify [README.md](README.md), [overnight-training.md](docs/overnight-training.md) | Usage |

Reuse: [StrengthProxy.scala](src/main/scala/org/deeplearning4j/scalphagozero/benchmark/StrengthProxy.scala), [StrengthProxyResult](src/main/scala/org/deeplearning4j/scalphagozero/benchmark/BenchmarkResult.scala), [PolicyValueModels.load](src/main/scala/org/deeplearning4j/scalphagozero/ml/PolicyValueModels.scala), [TrainConfigParser](src/main/scala/org/deeplearning4j/scalphagozero/app/config/TrainConfigParser.scala) as the parse pattern.

---

### Task 1: EvalConfig + parser (TDD)

**Files:** Create the three config/test files above.

- [ ] Write `EvalConfigParserTest` mirroring [TrainConfigParserTest.scala](src/test/scala/org/deeplearning4j/scalphagozero/app/config/TrainConfigParserTest.scala): defaults; all overrides (`--challenger`, `--opponent`, `--games`, `--rounds`, `--board-size`, `--blocks`, `--seed`); unknown flag; flag without value.
- [ ] Run `sbt "testOnly org.deeplearning4j.scalphagozero.app.config.EvalConfigParserTest"` — expect compile/fail (types missing).
- [ ] Implement `EvalConfig` and `EvalConfigParser` (same while-loop/`require`/`IllegalArgumentException` style as train). Field names: `challengerPath`, `opponentPath`, `games`, `roundsPerMove`, `boardSize`, `blocks`, `seed`.
- [ ] Re-run test — PASS.
- [ ] Commit: `Add EvalConfig parser and unit tests.`

### Task 2: EvalRunner + ScalphaGoZero dispatch

**Files:** Create `EvalRunner.scala`; modify `ScalphaGoZero.scala`.

- [ ] Implement `EvalRunner.run(args)`:
  - Parse config; `MlBackend.fromEnvOrDefault`; `ZeroEncoder(boardSize)`.
  - If either path missing: `println`/`System.err` clear message, `sys.exit(1)`.
  - `PolicyValueModels.load` both paths; call `StrengthProxy.evaluate(challenger, opponent, encoder, games, roundsPerMove, seed)`.
  - Print banner (paths, games, rounds) and final line like `eval done: challengerWins=W/G (R%)`.
- [ ] In `ScalphaGoZero.main`, add `case "eval" => EvalRunner.run(argv.drop(1))` and update the unknown-mode help string to include `eval`.
- [ ] Commit: `Add eval mode using StrengthProxy.`

### Task 3: Docs

**Files:** [README.md](README.md) overnight section; [docs/overnight-training.md](docs/overnight-training.md) after “Morning: use the trained weights”.

- [ ] README: one short paragraph + default `sbt "runMain … ScalphaGoZero eval"` command under Overnight 9×9.
- [ ] overnight-training: “Morning: measure strength” subsection with the same command and note that ~50% ≈ same strength as seed.
- [ ] Commit: `Document eval win-rate CLI.`

### Task 4: Verify

- [ ] `sbt "testOnly org.deeplearning4j.scalphagozero.app.config.EvalConfigParserTest"`
- [ ] Manual smoke (optional, not CI): `sbt "runMain … ScalphaGoZero eval --games 2 --rounds 5"` against existing model files — expect 2 strength lines + summary. Skip if native/JVM flaky; parser tests are the gate.
