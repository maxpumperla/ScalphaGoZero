# GPU self-play

ScalphaGoZero keeps the CPU LibTorch jar by default (Mac and CI). On Windows or Linux, a GTX 1070-class card uses the JavaCPP GPU build of LibTorch **2.7.1-1.5.12**. That build's architecture list includes `sm_60`, which runs a Pascal 6.1 GPU. Do not switch this line to a CUDA 12.8+ wheel whose list starts at `sm_75`. A later RTX 5080 (`sm_120`) only needs a jar swap, a check that the log prints `device=cuda`, and a retune of the two knobs below.

This Windows 10 box (driver 582.66, `nvidia-smi` CUDA 13.0) does not need a separate CUDA toolkit. The `cuda-redist` jars ship CUDA 12.9.

## Build

```text
sbt -Dscalphago.cuda=true test
sbt -Dscalphago.cuda=true assembly
```

`sbt test` and `sbt assembly` without the flag stay on the CPU jar. `-Dscalphago.cuda=true` replaces that host classifier with the full `windows-x86_64-gpu` / `linux-x86_64-gpu` LibTorch jar (it is not a second copy of `torch_cpu` beside the CPU jar). Forked `test` and `run` also get `-Dorg.bytedeco.javacpp.platform.extension=-gpu` and a separate JavaCPP cache under `target/javacpp-cuda`, so a previously extracted CPU build is not loaded by mistake. A fat jar needs the same extension property on the `java` command (`JAVACPP_PLATFORM_EXTENSION=-gpu` in `trainOvernight.bat`). A GPU build can still run on CPU when `SCALPHAGO_DEVICE=cpu`.

`SCALPHAGO_DEVICE` is `auto`, `cpu`, or `cuda`. `auto` (the default) uses CUDA when `torch.cuda.isAvailable` is true, otherwise CPU. `cuda` fails if the GPU jar or the driver is missing.

## Knobs

| Knob | Default | Meaning |
| --- | --- | --- |
| `--eval-batch` | 8 | Maximum rows in one network call. `1` is the old sequential search. GTP stays at 1. |
| `--parallel-games` | 4 | Self-play games in flight, sharing one inference thread. |

Defaults are small enough to run a 9×9 net beside the desktop on an 8 GB card. They are not a tuned peak for that card.

## Check on this PC

CPU:

```text
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke --rounds 20 --episodes 4 --eval-batch 1 --parallel-games 1"
```

GPU:

```text
sbt -Dscalphago.cuda=true "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke --rounds 20 --episodes 4 --eval-batch 8 --parallel-games 4"
```

The GPU run prints `device=cuda` and should report a lower `simulationSeconds` than the CPU command on the same machine. Checkpoints stay `scalphago-storch-v1` and load on a CPU Mac.

Overnight training on Windows is `trainOvernight.bat` (Temurin 21 in `JAVA_HOME`, jar built with `-Dscalphago.cuda=true`). Set `JAVACPP_PLATFORM_EXTENSION=-gpu` before launching that jar. The script does not set `SCALPHAGO_DEVICE`, so a CPU jar still trains. The Mac overnight script stays on the CPU jar until a GPU machine is the one used overnight.
