# ML backend decision (Phase 5 spike + Phase 6 migration)

**Date:** 2026-11-26  
**Default backend:** `storch` (`MlBackend.Storch`)  
**Abstraction:** `org.deeplearning4j.scalphagozero.ml.PolicyValueModel`

## Goal

Keep ScalphaGoZero trainable and GTP-compatible while making the neural net swappable.
Storch was preferred; DJL was the fallback; DL4J was the control baseline.

## Phase 5 spike outcome

| Candidate | Result |
|-----------|--------|
| **Storch** (`io.github.mullerhai:storch_core:0.7.6-1.5.12` + LibTorch 2.7.1) | **Selected.** Dual ResNet create / train / infer / `.storch` save-load works on macos-arm64. |
| Official `dev.storch` snapshots | Unusable (404). |
| DJL + PyTorch | Not needed — Storch cleared the spike. |
| DL4J 1.0.0-M2.1 (control) | Works historically, but JavaCPP **1.5.8** clashes with Storch’s **1.5.12** natives — cannot coexist on one classpath. |

**Decision:** hard cutover to Storch. Drop DL4J/ND4J from the main runtime path rather than maintain a dual-native classpath.

## What shipped in Phase 6

| Piece | Status |
|-------|--------|
| `PolicyValueModel` / `TrainingBatch` / `Prediction` | Done — agents/encoder/experience use JVM `Array[Float]` NCHW |
| `StorchPolicyValueModel` + `DualResNetNet` (256-ch residual) | Done — soft CE policy + MSE+sigmoid value |
| Checkpoint format `.storch` | Done — custom binary state_dict (not compatible with DL4J ZIP `.model`) |
| Factory `PolicyValueModels` + `--backend` / `SCALPHAGO_ML_BACKEND` | Done — default `storch`; `dl4j` fails fast |
| DL4J adapters / Keras import / ND4J on classpath | Removed |
| Fresh 5×5 / 9×9 checkpoints | Regenerated via `GenerateStorchCheckpoints` |

## Scorecard (post-cutover)

| Criterion | Storch (default) | DJL (fallback, unused) | DL4J (retired) |
|-----------|------------------|------------------------|----------------|
| Scala fit | Requires **3.6.4+** (TASTy from storch_core) | Java-first | Worked on 3.3 LTS |
| 5×5 train/infer | Green | Not prototyped | Historical baseline |
| Apple Silicon | LibTorch `macosx-arm64` | Possible | CPU via nd4j-native |
| Checkpoints | `.storch` | Engine-specific | Legacy `.model` ZIP |
| Maintenance | Active Maven Central publish | Active (Amazon) | Stale (last Maven 2022) |

## Recommendation (locked in)

1. **Ship Storch as the only production backend.**
2. Keep `MlBackend.Dl4j` as a named enum value that throws, so CLI/env mistakes are clear.
3. Revisit DJL only if Storch natives regress on a required platform.

## How to select a backend

```bash
# default (storch)
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke"

export SCALPHAGO_ML_BACKEND=storch
sbt "runMain … benchmark --config smoke --backend storch"

# regenerate checked-in Dual-ResNet weights
sbt "runMain org.deeplearning4j.scalphagozero.app.GenerateStorchCheckpoints"
```

GTP / Demo / benchmarks load `models/model_size_*_layers_*.storch`.
