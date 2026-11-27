# ScalphaGoZero [![CI](https://github.com/barrybecker4/ScalphaGoZero/actions/workflows/ci.yml/badge.svg)](https://github.com/barrybecker4/ScalphaGoZero/actions/workflows/ci.yml)

ScalphaGoZero is an independent implementation of DeepMind's AlphaGo Zero in Scala.
The neural net is a Dual ResNet policy/value model on [Storch](https://storch.dev/) (LibTorch),
behind a small [`PolicyValueModel`](src/main/scala/org/deeplearning4j/scalphagozero/ml/PolicyValueModel.scala) interface.

ScalphaGoZero is mainly an engineering effort to demonstrate how complex and successful systems
in machine learning are not bound to Python anymore. With LibTorch via Storch and the mature
infrastructure of the JVM, languages like Scala can offer a viable alternative for data scientists.

This project is a Scala port of the AlphaGo Zero module found in
[Deep Learning and the Game of Go](https://github.com/maxpumperla/deep_learning_and_the_game_of_go).

## Getting started

To run after cloning, do

```bash
cd ScalphaGoZero
sbt run
```

[This application](src/main/scala/org/deeplearning4j/scalphagozero/app/ScalphaGoZero.scala)
will set up two opponents, simulate some specified number of games between them using the
AlphaGo Zero methodology and train one of the opponents with the experience data
gained from the games. You can also accumulate training experience in a saved model and use that model later.

Regenerate checked-in Dual-ResNet checkpoints (5×5 and 9×9) with:

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.GenerateStorchCheckpoints"
```

### GTP Client (Sabaki)

Build a fat jar that speaks [GTP](https://www.lysator.liu.se/~gunnar/gtp/) for Go GUIs such as [Sabaki](https://sabaki.yichuanshen.de/):

```bash
sbt assembly
```

Prefer the platform wrappers (`gtpClient.sh` / `gtpClient.bat`): they pass JVM flags required for LibTorch/JavaCPP. A bare `java -jar … gtp` without those flags often dies with `SIGSEGV` in `libjnitorch` during Dual-ResNet construction.

GTP mode reads commands from stdin (Sabaki does this for you). A quick smoke test from the project root:

```bash
chmod +x gtpClient.sh   # once, on macOS/Linux
printf 'protocol_version\nname\nboardsize 5\nclear_board\ngenmove b\nquit\n' | ./gtpClient.sh
```

You should see GTP replies such as `= 2`, `= ScalphaGoZero`, and a move like `= a3`.

For Sabaki, point the engine at the wrapper script for your OS (not a raw `java -jar` command). The wrappers live in the repo root and launch the fat jar in GTP mode.

#### macOS

1. From the project root, make the shell wrapper executable (once):
   ```bash
   chmod +x gtpClient.sh
   ```
2. In Sabaki, open **Engines → Manage Engines** and add an engine:
   - **Path:** absolute path to `gtpClient.sh`  
     (e.g. `/Users/<user>/projects/ScalphaGoZero/gtpClient.sh`)
   - **Initial directory / working directory:** the project root  
     (e.g. `/Users/<user>/projects/ScalphaGoZero`) so relative `models/` paths resolve.
   - **Arguments (optional):** `--layers 3` for 9×9, `--rounds 50` for faster moves.
3. Prefer **Temurin / OpenJDK 21**. `gtpClient.sh` auto-picks
   `/Library/Java/JavaVirtualMachines/temurin-21.jdk/...` when present.
   JDK 25+ has been seen to **SIGSEGV mid-`genmove`** (Sabaki: “failed to generate a move”).
4. Prefer **one** engine vs human on 9×9 first (two engine instances each load a Dual-ResNet).
5. GTP loads `models/model_size_9_layers_3_trained.storch` when that file exists (overnight output);
   otherwise `models/model_size_9_layers_3.storch`. Check Sabaki’s console for
   `[ScalphaGoEngine] loading …` so you know which weights are live.
   Optional explicit copy still works:
   `cp models/model_size_9_layers_3_trained.storch models/model_size_9_layers_3.storch`

#### Windows

1. In Sabaki, open **Engines → Manage Engines** and add an engine:
   - **Path:** absolute path to `gtpClient.bat`  
     (e.g. `C:\Users\you\projects\ScalphaGoZero\gtpClient.bat`)
   - **Initial directory / working directory:** the project root  
     (e.g. `C:\Users\you\projects\ScalphaGoZero`).
2. Ensure `java` is on your PATH.

![add ScalphaGoZero engine to Sabaki](images/sabaki_manage_engines.PNG)

Then **File → New**. For Black, White, or both, select the ScalphaGoZero engine you added. The engine loads a checkpoint from `models/` for the chosen board size (5×5: `models/model_size_5_layers_2.storch`; 9×9: `models/model_size_9_layers_3.storch`).

![Sabaki play with ScalphaGoZero engine](images/sabaki_gtp_game.PNG)

While the engine runs, information and errors go to `output.log` in the working directory.

### Benchmarks (Phase 0 baseline)

Use the non-interactive benchmark harness to measure training throughput and a small-board strength proxy against the frozen 5×5 checkpoint in `models/`.

```bash
# Tiny harness check (seconds–minutes)
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config smoke"

# Official modernization baselines (can take a long time on CPU)
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config A"
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero benchmark --config B"
```

Results append to [`performance/benchmark-results.csv`](performance/benchmark-results.csv). Side-by-side interpretation: [`performance/COMPARISON.md`](performance/COMPARISON.md). Historical 2020 GPU timings remain in [`performance/performance-results.csv`](performance/performance-results.csv) for reference only (different hardware/stack).

| Config | Board | Blocks | MCTS rounds | Episodes | Eval games |
|--------|------:|-------:|------------:|---------:|-----------:|
| smoke  | 5     | 2      | 5           | 2        | 2          |
| A      | 5     | 2      | 50          | 20       | 10         |
| B      | 5     | 2      | 100         | 50       | 10         |

Optional overrides: `--backend storch`, `--rounds`, `--episodes`, `--batch`, `--eval-games`, `--eval-rounds`, `--seed`, `--model`.  
Env: `SCALPHAGO_ML_BACKEND` (default `storch`).

**Smoke snapshot (same Mac aarch64 CPU):** Phase 0 DL4J baseline ~26 s/episode → **1.2.0 Storch ~0.2–1.3 s/episode** (~20–100×). Strength on smoke (n=2) is noisy; use config A for a 10-game proxy. See COMPARISON.md.

### Overnight 9×9 training (`trainOvernight.sh`)

Self-play runs in **small chunks**, each in a **fresh JVM**, so LibTorch/JavaCPP native memory (`nopointergc`) cannot grow into a SIGKILL that wipes the whole night. The shipped 9×9 checkpoint is left alone; training writes `models/model_size_9_layers_3_trained.storch`. Within a chunk, weights are checkpointed after every training batch.

**Do not use** interactive `sbt run` Demo or a single huge `benchmark` job for this — those keep one JVM forever and often die with exit **137** (SIGKILL) or a LibTorch **SIGSEGV**.

#### Setup (once)

```bash
cd /path/to/ScalphaGoZero
sbt assembly          # fat jar makes each chunk much faster to start
chmod +x trainOvernight.sh
```

#### Clean restart (recommended after weak / polluted runs)

Do **not** keep training a `_trained` file that was filled with low-MCTS smoke chunks (5/25 sims). Wipe it and copy from the shipped random seed, then train at a **consistent** MCTS depth:

```bash
sbt assembly
mkdir -p models/archive
mv -f models/model_size_9_layers_3_trained.storch \
  "models/archive/model_size_9_layers_3_trained-$(date +%Y%m%d-%H%M).storch" 2>/dev/null || true
cp models/model_size_9_layers_3.storch models/model_size_9_layers_3_trained.storch

# Prefer Temurin 21 for LibTorch stability (script also auto-picks it when present).
export JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home

# Full night: consistent 100 MCTS — do not drop ROUNDS for "smoke" into this same file.
DURATION_HOURS=8 EPISODES=5 ROUNDS=100 BATCH=5 ./trainOvernight.sh
```

Short sanity check (same MCTS depth, short wall clock — still do not mix lower `ROUNDS` into the eval weights):

```bash
DURATION_SECS=600 EPISODES=5 ROUNDS=100 BATCH=5 ./trainOvernight.sh
```

Watch progress:

```bash
tail -f logs/train-overnight-$(date +%Y%m%d).log
```

You should see `episode N/5`, then `checkpoint saved after episode …`, then `Chunk K OK`. Restart Sabaki afterward so GTP reloads `_trained`.

#### Full overnight (default: 6h, 10 episodes × 50 MCTS per chunk)

```bash
# Script auto-wraps with macOS caffeinate to reduce sleep kills.
./trainOvernight.sh
```

Env overrides: `DURATION_HOURS` (or `DURATION_SECS` for short tests), `EPISODES`, `ROUNDS`, `BATCH`, `MODEL`, `SEED_MODEL`, `MAX_CONSECUTIVE_FAILURES`.  
Logs: `logs/train-overnight-YYYYMMDD.log`. PID file: `logs/train-overnight.pid`.

One-shot chunk without the loop (useful for debugging):

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --episodes 2 --rounds 10 --batch 2"
# or, after assembly:
java -Xmx16G -Dorg.bytedeco.javacpp.nopointergc=true \
  -Dorg.bytedeco.javacpp.maxbytes=8G -Dorg.bytedeco.javacpp.maxphysicalbytes=24G \
  --enable-native-access=ALL-UNNAMED \
  -jar target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar \
  train --episodes 5 --rounds 25 --batch 5
```

#### Morning: use the trained weights in Sabaki/GTP

GTP prefers `model_size_<size>_layers_<n>_trained.storch` when present (overnight output),
so Sabaki should pick up new weights after a restart with no copy step. Confirm in the console:
`[ScalphaGoEngine] loading models/model_size_9_layers_3_trained.storch`.

To pin the shipped name instead:

```bash
cp models/model_size_9_layers_3.storch models/model_size_9_layers_3.storch.bak
cp models/model_size_9_layers_3_trained.storch models/model_size_9_layers_3.storch
```

#### Failure cheat-sheet

| Symptom | Meaning | What to do |
|---------|---------|------------|
| `exit 137` | SIGKILL (often native memory) | Lower `EPISODES` / `ROUNDS`; close other JVMs; keep chunked restarts |
| `SIGSEGV` / exit 134 / Abort trap 6 | Known flaky LibTorch crash (often at JVM *startup*) | Script quiet-retries up to `STARTUP_RETRIES` (default 8) before counting a hard failure |
| Log stops after banner, no `Attempt … OK/FAILED` | Job/sleep killed the shell before it could log | Use Terminal + `caffeinate`; check `logs/train-overnight.pid` |
| No `episode N/M` lines | Old fat jar or hung process | `sbt assembly` then restart script |

### ML backends

Agents/GTP talk to [`PolicyValueModel`](src/main/scala/org/deeplearning4j/scalphagozero/ml/PolicyValueModel.scala).
The default (and only) runtime backend is **Storch** (`*.storch` checkpoints under `models/`).
DL4J was removed from the classpath after a Storch-first spike; see [`docs/ml-backend-decision.md`](docs/ml-backend-decision.md).

### AGZ fidelity (1.2.0)

MCTS uses network-value leaves by default, Dirichlet noise + temperature on self-play, and a tanh value head in [-1, 1].
Legacy MC leaf eval remains behind `useMcPlayout=true`. See [`docs/agz-fidelity.md`](docs/agz-fidelity.md).

### Dependencies (1.2.0)

| Component | Version | Notes |
|-----------|---------|-------|
| Scala | **3.6.4** | Required to read `storch_core` TASTy (3.3 LTS cannot) |
| Storch | **0.7.6-1.5.12** | `io.github.mullerhai:storch_core` on Maven Central |
| LibTorch / OpenBLAS | 2.7.1-1.5.12 / 0.3.30-1.5.12 | JavaCPP natives; classifier matches host OS/arch |
| sbt | 1.11.7 | |
| Logback | 1.2.13 | |

## Core Concepts

Quite a few concepts are needed to build an AlphaGoZero system, ScalphaGoZero is intended
as a software developer friendly approach with clean abstractions to help users get 
started. Many of the concepts used here can be reused for other games, only the basics are
really designed for the game of Go.

- Basics: To let a computer play a game you need to code the basics of the game, including 
what a [Go board](https://github.com/maxpumperla/ScalphaGoZero/blob/master/src/main/scala/org/deeplearning4j/scalphagozero/board/GoBoard.scala),
a [player](https://github.com/maxpumperla/ScalphaGoZero/blob/master/src/main/scala/org/deeplearning4j/scalphagozero/board/Player.scala),
a [move](https://github.com/maxpumperla/ScalphaGoZero/blob/master/src/main/scala/org/deeplearning4j/scalphagozero/board/Move.scala) or 
the current [game state](https://github.com/maxpumperla/ScalphaGoZero/blob/master/src/main/scala/org/deeplearning4j/scalphagozero/board/GameState.scala) is.
Notably, the [Zobrist hashing technique](https://github.com/maxpumperla/ScalphaGoZero/blob/master/src/main/scala/org/deeplearning4j/scalphagozero/board/ZobristHashing.scala)
is implemented in the Go board class to speed up computation. 
- [Encoders](src/main/scala/org/deeplearning4j/scalphagozero/encoders/Encoder.scala):
Game states and moves need to be translated into something a neural network can
use for training and predictions, namely float tensors (`Array[Float]` NCHW).
AlphaGo Zero needs a specific [ZeroEncoder](src/main/scala/org/deeplearning4j/scalphagozero/encoders/ZeroEncoder.scala),
but many other encoders are feasible and can be implemented by the user.
- [Agents](src/main/scala/org/deeplearning4j/scalphagozero/agents/Agent.scala):
A Go-playing agent knows how to play a game, by selecting the next move, and handles game state information
internally. For AlphaGo Zero you need a [ZeroAgent](src/main/scala/org/deeplearning4j/scalphagozero/agents/ZeroAgent.scala),
but other agents with simpler methodology can also lead to decent results.
- [Models](src/main/scala/org/deeplearning4j/scalphagozero/ml/storch):
To select a move, agents need machine learning models to predict the value of the current position (value function)
and how well a next move would probably work (policy function). In AlphaGo Zero both of these
components are integrated into one deep neural network, with a so called policy and value head.
The Dual ResNet lives in [`DualResNetNet`](src/main/scala/org/deeplearning4j/scalphagozero/ml/storch/DualResNetNet.scala)
and is exposed through [`StorchPolicyValueModel`](src/main/scala/org/deeplearning4j/scalphagozero/ml/storch/StorchPolicyValueModel.scala).
- [Scoring](src/main/scala/org/deeplearning4j/scalphagozero/scoring):
To play actual games, agents need the ability to estimate scores at the end of a game to decide
who won and reinforce the signals leading to victory (and weaken those leading to defeat). This
includes territory estimation and reporting game results.
- [Experience](src/main/scala/org/deeplearning4j/scalphagozero/experience):
When opponents play many games against each other, they generate game play data, or experience,
that can be used for training the agents. We use [experience collectors](src/main/scala/org/deeplearning4j/scalphagozero/experience/ExperienceCollector.scala)
to store this information.
- [Simulation](src/main/scala/org/deeplearning4j/scalphagozero/simulation/ZeroSimulator.scala):
The last piece needed to run your own AlphaGo Zero is to create a simulation between two `ZeroAgent`
instances. The simulation stores experience data and lets your agents learn from it, so they
become better players over time.

## Contributing

Ideas and planned improvements live in
[GitHub Issues](https://github.com/maxpumperla/ScalphaGoZero/issues).
Pull requests that fix bugs or advance an open issue are welcome.
