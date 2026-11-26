# ML backend decision (Phase 5 spike folded into Phase 6)

**Date:** 2026-11-26  
**Default backend:** `dl4j` (`MlBackend.Dl4j`)  
**Abstraction:** `org.deeplearning4j.scalphagozero.ml.PolicyValueModel`

## Goal

Keep ScalphaGoZero trainable and GTP-compatible while making the neural net swappable
(Storch preferred long-term, DJL as fallback, DL4J as control).

## What shipped in Phase 6

| Piece | Status |
|-------|--------|
| `PolicyValueModel` / `TrainingBatch` / `Prediction` | Done — agents, encoder, experience use JVM `Array[Float]` only |
| `Dl4jPolicyValueModel` | Done — wraps `ComputationGraph`; loads/saves ZIP `.model` |
| Factory `PolicyValueModels` + `--backend` / `SCALPHAGO_ML_BACKEND` | Done |
| Storch Dual ResNet on classpath | **Deferred** — see blockers |
| DJL adapter | Not started — same trait is the extension point |

## Scorecard

| Criterion | DL4J (control) | Storch (preferred) | DJL + PyTorch (fallback) |
|-----------|----------------|--------------------|---------------------------|
| Scala 3.3 fit | Works today | Designed for Scala 3 | Java-first; usable from Scala |
| 5×5 train/infer | Green (CI + smoke) | Blocked by natives clash | Not prototyped |
| Apple Silicon | CPU via nd4j-native | Needs LibTorch macosx-arm64 + matching JavaCPP | Possible via PyTorch engine |
| Checkpoint story | Existing `.model` ZIP | Own format (`.storch`); no converter yet | Engine-specific |
| Maintenance | Stale (last Maven 2022) | Active but snapshot / early | Active (Amazon) |
| Migration cost | Zero (adapter) | High until JavaCPP unified | Medium |

## Blocker: JavaCPP line clash

- Current DL4J/ND4J **1.0.0-M2.1** pulls OpenBLAS / JavaCPP **1.5.8**.
- Official Storch install ([storch.dev](https://storch.dev/installation.html)) wants PyTorch / OpenBLAS **1.5.10**.
- Loading both native stacks in one process is unreliable; we do **not** add Storch to the default
  `libraryDependencies` until DL4J is removed or versions align.

`StorchPolicyValueModel.create/load` therefore fails fast with a clear message; factory wiring is ready.

## Recommendation

1. **Stay on DL4J as the default runtime** behind `PolicyValueModel` (this phase).
2. **Next migration step:** either (a) sbt subproject `storch` with its own JavaCPP line and no ND4J, or (b) hard cutover that drops DL4J and implements Dual ResNet in Storch (original Phase 6 exit criteria).
3. **DJL:** implement `DjlPolicyValueModel` against the same trait if Storch remains blocked on macOS ARM; do not invent a second abstraction.

## How to select a backend

```bash
# default
sbt "runMain … benchmark --config smoke"

# explicit
sbt "runMain … benchmark --config smoke --backend dl4j"
export SCALPHAGO_ML_BACKEND=dl4j

# storch — fails until natives are enabled
sbt "runMain … benchmark --config smoke --backend storch"
```

GTP / Demo load `models/model_size_*_layers_*.model` via the DL4J adapter only.
