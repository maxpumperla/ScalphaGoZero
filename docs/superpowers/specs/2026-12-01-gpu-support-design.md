# GPU support design (issue 35)

**Date:** 2026-12-01
**Status:** Approved design, pending spec review
**Issue:** [better GPU support](https://github.com/maxpumperla/ScalphaGoZero/issues/35)

## Goal

Train and evaluate the existing Dual ResNet on an NVIDIA GPU from this Windows 10 machine, with the network on a chosen device, MCTS leaves evaluated in batches, and several self-play games feeding those batches. A checkpoint written here loads on the Mac with the current file format. Success on this PC is a correct GPU run whose simulation time beats the same workload on this PC's CPU.

## Machine and stack

This checkout is Windows 10, GTX 1070 (8 GB, compute capability 6.1), driver 582.66. `nvidia-smi` reports CUDA 13.0 and about 1.6 GB already in use by the desktop. No separate CUDA toolkit install is required. JavaCPP redistributable jars carry the runtime.

Stay on the versions already in `build.sbt`:

| Piece | Version |
| --- | --- |
| Scala | 3.6.4 |
| sbt | 1.11.7 |
| JDK | Temurin / OpenJDK 21 |
| Storch | `io.github.mullerhai:storch_core:0.7.6-1.5.12` |
| LibTorch | `org.bytedeco:pytorch:2.7.1-1.5.12` |
| OpenBLAS | `org.bytedeco:openblas:0.3.30-1.5.12` |
| CUDA / cuDNN redist | `12.9-9.10-1.5.12` |

The JavaCPP 1.5.12 GPU build of LibTorch 2.7.1 uses `TORCH_CUDA_ARCH_LIST=5.0;6.0;7.0;8.0;9.0`. An `sm_60` cubin runs on this 6.1 card. Do not switch this work to a CUDA 12.8+ wheel whose arch list starts at `sm_75`. That wheel has no kernel for the 1070. Swapping natives for a future RTX 5080 (`sm_120`) is a later half-day task, not this change.

Mac and CI keep the CPU classifier. CPU and GPU LibTorch jars never share a classpath. A GPU build can still run the module on CPU when the device is `cpu`.

## Approaches considered

**Shared inference worker (chosen).** One thread owns LibTorch. Game threads submit encoded positions. The worker groups them and calls `predictBatch` under the existing `NativeLock`. Several games, plus a few in-flight leaves per tree, are what fill the GPU.

**Single-tree batching only.** One game gathers leaves with virtual loss. A 5×5 tree often cannot fill the card, and the issue's speedup comes from several games feeding one batch.

**One process per game.** Each JVM would load its own Dual ResNet onto an 8 GB card. The native lock exists because LibTorch is not safe that way.

## Architecture

`PolicyValueModel` stays a JVM `Array[Float]` API. CUDA exists only inside `StorchPolicyValueModel`.

```scala
def predict(state: Array[Float], shape: Array[Int]): Prediction
def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction]
def fit(batch: TrainingBatch): Unit
def save(path: Path): Unit
```

`shape` for `predictBatch` is NCHW with `shape(0) == batch rows`. `predict` is a batch of one and returns that single `Prediction`. GTP and current tests keep calling `predict`.

### Device

New `ComputeDevice` in `org.deeplearning4j.scalphagozero.ml`:

```scala
enum ComputeDevice { case Cpu, Cuda }

object ComputeDevice {
  def resolve(name: String, cudaAvailable: Boolean): ComputeDevice
  def fromEnvOrDefault(cudaAvailable: Boolean): ComputeDevice
}
```

`fromEnvOrDefault` reads `SCALPHAGO_DEVICE`. The default name is `auto`.

| Name | Result |
| --- | --- |
| `auto` and CUDA is available | `Cuda` |
| `auto` and CUDA is not available | `Cpu`, and one stdout line: `SCALPHAGO_DEVICE=auto: CUDA unavailable, using CPU` |
| `cpu` | `Cpu` |
| `cuda` and CUDA is available | `Cuda` |
| `cuda` and CUDA is not available | `IllegalStateException` whose message says the CPU LibTorch jar is on the classpath, or the driver cannot see a GPU |
| anything else | `IllegalArgumentException` listing `auto`, `cpu`, `cuda` |

`StorchPolicyValueModel.create` and `load` resolve the device once. On `Cuda` they print `device=cuda`. On `Cpu` they print `device=cpu`.

Order of construction:

1. Build `DualResNetNet` on CPU, or load the state dict on CPU.
2. `net.to(device)` using `torch.Device.CUDA` or `torch.Device.CPU`.
3. Then construct `Adam` on the parameters, so optimizer state lives on the same device.

`toTensor` builds a CPU float tensor, reshapes it, and moves it with `.to(device)`. Forward outputs are copied back to JVM arrays with softmax over move dimension 1 and `tanh` on the value head, matching today's `predict`. `save` keeps writing `tensor.cpu()` floats. The magic string stays `scalphago-storch-v1`. A file saved on the 1070 loads with the current reader on a CPU Mac.

### Inference service

New `InferenceService` in the same package. Game threads do not call LibTorch.

```scala
final class InferenceService(
    model: PolicyValueModel,
    evalBatchSize: Int,
    parallelGames: Int,
    coalesceMs: Int = 2,
    requestTimeoutMs: Long = 300000L
) {
  def predict(state: Array[Float], shape: Array[Int]): Prediction
  def predictAll(states: Array[Array[Float]], shape: Array[Int]): Array[Prediction]
  def close(): Unit
}
```

`predict` is `predictAll` of one row. `predictAll` enqueues every row, then blocks until every one of those rows has a result. One game thread can put `k` leaves in flight. It must not block on the first row before the other `k - 1` rows are queued.

`evalBatchSize` is the maximum number of rows in one `predictBatch`. Default is 8. The consumer takes queued rows in FIFO order. It waits up to `coalesceMs` (2 ms) after the first queued row so the rest of a `predictAll`, and other games, can join. If the queue already holds `evalBatchSize` rows, it runs immediately. A `predictAll` larger than `evalBatchSize` finishes across more than one `predictBatch`. Each `predictBatch` runs under `StorchPolicyValueModel.NativeLock`. A row still waiting after 300000 ms fails with a timeout whose message includes `evalBatchSize` and `parallelGames`. That failure completes the whole `predictAll` that owns the row.

`close` stops the consumer and fails any queued caller. `Trainer` calls `close` only after the last `fit`.

When `evalBatchSize` is 1 and `parallelGames` is 1, `ZeroAgent` calls `model.predict` on the game thread and no service thread is started. That is the GTP and fidelity-test path.

### Search

`ZeroTreeNode` gains `undoVisit(move, value)`, the inverse of `recordVisit`: decrement `totalVisitCount` and that branch's visit count, and subtract `value` from the branch total.

For `evalBatchSize == 1`, `selectMove` stays the current loop. Root creation is one `predict`. Each new leaf is one `predict`.

For `evalBatchSize > 1`:

1. Create the root with one `predict`, then apply Dirichlet noise as today.
2. While simulations remain, let `k = min(evalBatchSize, remaining)`.
3. Walk `k` leaves from the root. After each walk, before the next walk, apply a virtual loss on that path by `recordVisit(move, -1.0)` from the leaf edge up through every ancestor edge.
4. Submit the `k` encoded positions with one `InferenceService.predictAll`.
5. For each result, `undoVisit(move, -1.0)` along that path, build the child with `ZeroTreeNodeCreator.createNodeFromPrediction`, and run the existing value backup (`-child.value`, then negate up the tree).

`ZeroTreeNodeCreator.createNode` remains the one-position helper and calls `predict`. `createNodeFromPrediction(gameState, prediction, move, parent)` is the new helper that only builds the node. Priors that contain NaN still throw `IllegalArgumentException`.

Virtual loss changes which leaves are chosen whenever `k > 1`. `evalBatchSize == 1` does not apply a virtual loss. GTP and `ZeroAgent.forEval` keep `evalBatchSize = 1`. Self-play, `train`, and `benchmark` default to 8.

### Parallel self-play

`Trainer.runSimulationsAndTrain` takes `parallelGames: Int` (default 4) and the shared `InferenceService` when one was started.

Games run in waves of `min(parallelGames, episodes still to play)`. Each game has its own black and white `ZeroAgent`, its own collectors, and its own `Random`. Game index `i` in the whole run uses seeds `seed + 2L * i` and `seed + 2L * i + 1`. Agents in a wave share one model and one service.

`java.util.Random` is not shared across threads. Opening Pass–Pass still calls `abandonEpisode` on that game only.

After a wave joins, add its games to the finished count. `nextFitAt` starts at `batchSize`. When `finished >= nextFitAt`, combine every collector saved since the previous `fit` with `ZeroExperienceBuffer.combineExperience` and call `fit` once. Then set `nextFitAt` to `(finished / batchSize + 1) * batchSize`, using integer division. One wave that jumps across two boundaries still fits once. After the last wave, `fit` any games still unfitted. If the combined buffer has zero examples, skip `fit` and skip that checkpoint save. All game threads have returned before `fit`, so the worker is idle. `StorchPolicyValueModel.fit` takes `NativeLock`.

Example: `batchSize = 5`, `parallelGames = 4`, `episodes = 10`. The first wave plays 4 games and does not fit. The second wave plays 4 more (`finished = 8`) and fits all 8. The last wave plays 2 and fits those 2.

`TrainRunner.Config` and `BenchmarkConfig` gain `evalBatchSize: Int = 8` and `parallelGames: Int = 4`. CLI flags `--eval-batch` and `--parallel-games` are accepted by `train` and `benchmark`. The startup line prints both values and the device.

`BenchmarkResult` CSV gains three columns at the end, so existing rows stay readable: `evalBatchSize,parallelGames,device`. `performance/COMPARISON.md` states that rows written after this change carry those columns and are not a continuation of the earlier CPU-only timing series.

## Dependencies

`build.sbt` keeps today's CPU classifier unless the JVM property `scalphago.cuda` is `true` (`sbt -Dscalphago.cuda=true`). The flag replaces the CPU pytorch classifier. It does not add a second one.

Host token is `windows-x86_64` on Windows and `linux-x86_64` on Linux. CUDA is not enabled for macOS. The GPU pytorch classifier is `{host}-gpu`.

Added when the flag is set, all at `12.9-9.10-1.5.12`, classifier `{host}` unless noted:

- `org.bytedeco:cuda` (no classifier, the API jar)
- `org.bytedeco:cuda` classifier `{host}`
- `org.bytedeco:cuda-redist` classifier `{host}` (cudart, cufft, curand, nvrtc, nvJitLink, cupti)
- `org.bytedeco:cuda-redist-cublas` classifier `{host}`
- `org.bytedeco:cuda-redist-cudnn` classifier `{host}`
- `org.bytedeco:cuda-redist-cusolver` classifier `{host}`
- `org.bytedeco:cuda-redist-cusparse` classifier `{host}`

OpenBLAS stays on the CPU `{host}` classifier. NCCL, NPP, nvcomp, and TensorRT are not dependencies. The LibTorch preset lists them as preloads. JavaCPP catches a missing preload and continues. The first GPU smoke is the check that this set loads.

`sbt assembly` without the flag stays the Mac/CI fat jar. `sbt -Dscalphago.cuda=true assembly` is the Windows and Linux GPU jar.

## Error handling

A failed `predictAll` undoes every virtual loss applied for that batch before the exception leaves `selectMove`. The service then fails every waiting caller with that same exception and stops. `Trainer` drops every collector from the failed wave, including games in that wave that already finished, and does not `fit` them. `abandonEpisode` clears an episode that had not committed yet. Finished games in the failed wave are discarded by throwing their collectors away, not by `abandonEpisode` alone.

There is no second attempt with a smaller batch. CUDA out-of-memory surfaces as the LibTorch exception.

A driver reset or a native abort kills the JVM. `trainOvernight.bat` uses a fresh JVM per chunk, the same retry counts as `trainOvernight.sh`, and the same checkpoint-after-`fit` behavior. JVM flags match the shell script (`-Xms4G`, `-Xmx16G`, JavaCPP `nopointergc`, `maxbytes=8G`, `maxphysicalbytes=24G`, the same `--add-opens` and `--enable-native-access`). The batch script has no `caffeinate` step. It documents `JAVA_HOME` for Temurin 21 and that the jar must be built with `-Dscalphago.cuda=true`. Env overrides include the shell script's variables plus `EVAL_BATCH` (default 8) and `PARALLEL_GAMES` (default 4). `SCALPHAGO_DEVICE` defaults to `auto` inside the app. The batch script does not force `cuda`, so a CPU jar still trains.

## Operator notes

Add `docs/gpu.md` and a short pointer from `README.md` and `docs/overnight-training.md`. The page states:

- This 1070 needs the 2.7.1-1.5.12 GPU classifier, not a CUDA 12.8+ build.
- Driver 582.66 is sufficient. The redist jars supply CUDA 12.9.
- Build, test, and the acceptance commands below.
- Knobs are `SCALPHAGO_DEVICE`, `--eval-batch`, and `--parallel-games`. Defaults are not tuned for an 8 GB card beyond being small enough to run beside the desktop. A later 5080 visit swaps the GPU jars, checks `device=cuda`, and retunes the two knobs.
- Mac overnight training stays `trainOvernight.sh` on the CPU jar until a GPU box is the one actually used overnight.

## Testing

### CI, CPU jar

Existing suites stay, including `PolicyValueModelsTest` save/load at value absolute error `1e-4` and policy L1 `1e-3`.

New tests:

| Test | Asserts |
| --- | --- |
| `ComputeDeviceTest` | The resolve table above, including the `cuda`-without-CUDA throw and the `auto` CPU fallback |
| `StorchPolicyValueModel` batch test | `predictBatch` of one row matches `predict`. A batch of four matches four separate `predict` calls on one tiny 5×5 net (`blocks = 1`) |
| `BatchedSearchTest` | With a fake model and `evalBatchSize = 1`, `selectMove` calls the model once per created node. With `evalBatchSize = 8`, at least one submission has more than one position, the chosen move is legal, and a model that throws on the second batch leaves visit counts at the pre-batch values |
| `InferenceServiceTest` | Two threads each call `predict` once on a service whose `evalBatchSize` is 8. One `predictBatch` has 2 rows. A service whose model throws completes both callers with that exception |
| `StorchCudaParityTest` | `assume(torch.cuda.isAvailable)`. One forward on CUDA is within value absolute error `1e-3` and policy L1 `1e-2` of the same weights on CPU. Save from the CUDA model, load with the current reader, and the loaded CPU forward matches the CUDA forward within those same tolerances |

`AgzFidelityTest` is unchanged and still uses `predict` one position at a time.

### This PC

CPU:

```text
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke --rounds 20 --episodes 4 --eval-batch 1 --parallel-games 1"
```

GPU:

```text
sbt -Dscalphago.cuda=true test
sbt -Dscalphago.cuda=true "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke --rounds 20 --episodes 4 --eval-batch 8 --parallel-games 4"
```

The GPU benchmark prints `device=cuda`, finishes, and reports a lower `simulationSeconds` than the CPU command on this machine. Games are not compared move for move. Full overnight training and a 5080 retune are out of scope.

## Files

Create:

- `src/main/scala/org/deeplearning4j/scalphagozero/ml/ComputeDevice.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/ml/InferenceService.scala`
- `src/test/scala/org/deeplearning4j/scalphagozero/ml/ComputeDeviceTest.scala`
- `src/test/scala/org/deeplearning4j/scalphagozero/ml/InferenceServiceTest.scala`
- `src/test/scala/org/deeplearning4j/scalphagozero/ml/StorchBatchPredictTest.scala`
- `src/test/scala/org/deeplearning4j/scalphagozero/ml/StorchCudaParityTest.scala`
- `src/test/scala/org/deeplearning4j/scalphagozero/agents/BatchedSearchTest.scala`
- `trainOvernight.bat`
- `docs/gpu.md`

Modify:

- `src/main/scala/org/deeplearning4j/scalphagozero/ml/PolicyValueModel.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/ml/storch/StorchPolicyValueModel.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/agents/ZeroTreeNode.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/agents/ZeroTreeNodeCreator.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/agents/ZeroAgent.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/app/Trainer.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/app/TrainRunner.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/benchmark/BenchmarkConfig.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/benchmark/BenchmarkRunner.scala`
- `src/main/scala/org/deeplearning4j/scalphagozero/benchmark/BenchmarkResult.scala`
- `build.sbt`
- `README.md`
- `docs/overnight-training.md`
- `performance/COMPARISON.md`

Fake `PolicyValueModel` implementations in existing tests gain a `predictBatch` that loops over rows and calls `predict`, so the new trait method does not force every test double to grow its own batching logic. The default lives on the trait:

```scala
def predictBatch(states: Array[Float], shape: Array[Int]): Array[Prediction] = {
  val n = shape(0)
  val row = states.length / n
  Array.tabulate(n) { i =>
    predict(states.slice(i * row, (i + 1) * row), shape.updated(0, 1))
  }
}
```

`StorchPolicyValueModel` overrides it with one forward.

## Out of scope

- RTX 5080, `sm_120`, and CUDA 12.8+ binaries
- Installing Linux on this PC
- Changing the `.storch` magic or layout
- Bit-identical CPU and GPU numerics
- Comparing self-play games move for move
- Batched search inside GTP (`forEval` stays at `evalBatchSize = 1`)
- More than one GPU
- One fat jar that contains both the CPU and GPU LibTorch natives
