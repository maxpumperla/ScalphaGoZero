# Overnight 9×9 training (`trainOvernight.sh` / `trainOvernight.bat`)

Self-play runs in **small chunks**, each in a **fresh JVM**, so LibTorch/JavaCPP native memory (`nopointergc`) cannot grow into a SIGKILL that wipes the whole night. The shipped 9×9 checkpoint is left alone; training writes `models/model_size_9_layers_3_trained.storch`. Within a chunk, weights are checkpointed after every training batch. `predict` / `fit` use JavaCPP `PointerScope` so temporary tensors are freed each call (without that, RSS climbed ~10 GB per episode and jetsam killed the JVM after `episode N/N`).

**Do not use** interactive `sbt run` Demo or a single huge `benchmark` job for this — those keep one JVM forever and often die with exit **137** (SIGKILL) or a LibTorch **SIGSEGV**.

Prefer **Temurin / OpenJDK 21** for LibTorch stability. The script prefers
`/Library/Java/JavaVirtualMachines/temurin-21.jdk/...` when present (even if
`JAVA_HOME` points at JDK 25+). Override with `SCALPHAGO_JAVA=/path/to/java` if needed.

## Setup (once)

```bash
cd /path/to/ScalphaGoZero
sbt assembly          # fat jar makes each chunk much faster to start
chmod +x trainOvernight.sh
```

## Clean restart (recommended after weak / polluted runs)

Do **not** keep training a `_trained` file that was filled with low-MCTS smoke chunks (5/25 sims). Wipe it and copy from the shipped seed, then train at a **consistent** MCTS depth for the whole run (do not mix `ROUNDS` values into the same file):

```bash
sbt assembly
mkdir -p models/archive
mv -f models/model_size_9_layers_3_trained.storch \
  "models/archive/model_size_9_layers_3_trained-$(date +%Y%m%d-%H%M).storch" 2>/dev/null || true
cp models/model_size_9_layers_3.storch models/model_size_9_layers_3_trained.storch

# Script prefers Temurin 21 automatically; optional override:
# export SCALPHAGO_JAVA=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java

# Example: 8h at 100 MCTS — pick one ROUNDS value and stick with it.
# BATCH=1 keeps the post-game fit/save spike small (exit 137 often hits there).
DURATION_HOURS=8 EPISODES=5 ROUNDS=100 BATCH=1 ./trainOvernight.sh
```

Short sanity check (same MCTS depth, short wall clock):

```bash
DURATION_SECS=180 EPISODES=5 ROUNDS=100 BATCH=1 ./trainOvernight.sh
```

Watch progress:

```bash
tail -f logs/train-overnight-$(date +%Y%m%d).log
```

You should see `episode N/5`, then `checkpoint saved after episode …`, then `Chunk K OK`. Restart Sabaki afterward so GTP reloads `_trained`.

## Full overnight (script defaults)

Defaults: **6h**, **10 episodes × 50 MCTS** per chunk, `BATCH=5`.

```bash
# Script auto-wraps with macOS caffeinate to reduce sleep kills.
./trainOvernight.sh
```

Env overrides: `DURATION_HOURS` (or `DURATION_SECS` for short tests), `EPISODES`, `ROUNDS`, `BATCH`, `MODEL`, `SEED_MODEL`, `MAX_CONSECUTIVE_FAILURES`, `STARTUP_RETRIES` (default **5**), `OOM_RETRY_SLEEP_SEC` (default **60** after exit 137), `SCALPHAGO_JAVA` (explicit java binary).  
JVM/native caps (defaults tuned for a busy 48 GB Mac): `JAVA_XMS` (**512m**), `JAVA_XMX` (**4G**), `JAVACPP_MAX_BYTES` (**4G**), `JAVACPP_MAX_PHYSICAL` (**8G**). Note: `maxphysicalbytes` only nudges GC; with `nopointergc=true` it does **not** cap RSS — scoped deallocation in the model does.  
Logs: `logs/train-overnight-YYYYMMDD.log`. PID file: `logs/train-overnight.pid`.

One-shot chunk without the loop (useful for debugging):

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --episodes 2 --rounds 10 --batch 2"
# or, after assembly (jar path matches `scalaVersion` / `version` in build.sbt):
java -Xms512m -Xmx4G -Dorg.bytedeco.javacpp.nopointergc=true \
  -Dorg.bytedeco.javacpp.maxbytes=4G -Dorg.bytedeco.javacpp.maxphysicalbytes=8G \
  --enable-native-access=ALL-UNNAMED \
  -jar target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar \
  train --episodes 5 --rounds 25 --batch 1
```

## Windows

Use [`trainOvernight.bat`](../trainOvernight.bat) the same way, with `JAVA_HOME` pointed at Temurin 21. Build the jar with `sbt -Dscalphago.cuda=true assembly` when this PC should train on the GPU. The script does not set `SCALPHAGO_DEVICE`, so a CPU jar still runs. Extra env vars: `EVAL_BATCH` (default 8) and `PARALLEL_GAMES` (default 4). Driver, jars, and the smoke commands are in [`gpu.md`](gpu.md).

## Morning: use the trained weights in Sabaki/GTP

GTP prefers `model_size_<size>_layers_<n>_trained.storch` when present (overnight output),
so Sabaki should pick up new weights after a restart with no copy step. Confirm in the console:
`[ScalphaGoEngine] loading models/model_size_9_layers_3_trained.storch`.

To pin the shipped name instead:

```bash
cp models/model_size_9_layers_3.storch models/model_size_9_layers_3.storch.bak
cp models/model_size_9_layers_3_trained.storch models/model_size_9_layers_3.storch
```

## Morning: measure strength

Compare frozen `_trained` to the Nov 28 seed without guessing from Sabaki. Defaults: 20 games, 50 MCTS; ~50% win rate ≈ same strength as the seed.

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero eval"
# optional: --games 40 --rounds 100 --challenger PATH --opponent PATH
```

## Failure cheat-sheet

| Symptom | Meaning | What to do |
|---------|---------|------------|
| `exit 137` after `episode N/N`, no `checkpoint saved` | SIGKILL during combine/`fit`/save (jetsam); historically also native tensor leak under `nopointergc` | Rebuild jar with `PointerScope` fix; use `BATCH=1`; Temurin 21; close Chrome/IDE; keep chunked restarts |
| `exit 137` mid-episode | SIGKILL under memory pressure | Lower `JAVA_XMX` / close other apps; try `EPISODES=1` |
| `SIGSEGV` / exit 134 / Abort trap 6 | Known flaky LibTorch crash (often at JVM *startup*) | Script quiet-retries up to `STARTUP_RETRIES` (default 5) before counting a hard failure |
| Log stops after banner, no `Attempt … OK/FAILED` | Job/sleep killed the shell before it could log | Use Terminal + `caffeinate`; check `logs/train-overnight.pid` |
| No `episode N/M` lines | Old fat jar or hung process | `sbt assembly` then restart script |
| Activity Monitor shows Physical Memory **0 bytes** / huge Swap | UI glitch after thrash; not ground truth | Quit/reopen Activity Monitor; trust `vm_stat` / `sysctl vm.swapusage` |

## Gated generation (Windows, Git Bash)

This is the run that can show a strength gain in one sitting. It does not use `trainOvernight.bat`. The seed and `model_size_9_layers_3_trained.storch` are not overwritten.

Smoke (a few minutes). Confirms the forked JVM is 17.0.6 and that a loss line appears. `SKIP_EVAL=1` skips the 40-game match.

```bash
cd /e/projects/scala_projects/ScalphaGoZero
export MSYS_NO_PATHCONV=1
GAMES=8 STEPS=2 MINIBATCH=32 SKIP_EVAL=1 bash generate-generation.sh
```

Full generation (about 15 minutes of self-play plus about one hour of CPU eval):

```bash
cd /e/projects/scala_projects/ScalphaGoZero
export MSYS_NO_PATHCONV=1
bash generate-generation.sh
```

Read `logs/generation-eval.log` for `eval done: challengerWins=W/40`. At 26 or more, the script copies the candidate to `models/promoted/gen-<timestamp>.storch` and prints the next `PARENT=...` command. Below 26 it deletes the candidate. A second rejection prints `Two generations were already rejected` and exits. Reset with `echo 0 > logs/generation-rejects` only after changing the learning rule.
