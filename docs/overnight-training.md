# Overnight 9×9 training (`trainOvernight.sh`)

Self-play runs in **small chunks**, each in a **fresh JVM**, so LibTorch/JavaCPP native memory (`nopointergc`) cannot grow into a SIGKILL that wipes the whole night. The shipped 9×9 checkpoint is left alone; training writes `models/model_size_9_layers_3_trained.storch`. Within a chunk, weights are checkpointed after every training batch.

**Do not use** interactive `sbt run` Demo or a single huge `benchmark` job for this — those keep one JVM forever and often die with exit **137** (SIGKILL) or a LibTorch **SIGSEGV**.

Prefer **Temurin / OpenJDK 21** for LibTorch stability. The script auto-picks
`/Library/Java/JavaVirtualMachines/temurin-21.jdk/...` when present; otherwise set `JAVA_HOME`.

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

export JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home

# Example: 8h at 100 MCTS — pick one ROUNDS value and stick with it.
DURATION_HOURS=8 EPISODES=5 ROUNDS=100 BATCH=5 ./trainOvernight.sh
```

Short sanity check (same MCTS depth, short wall clock):

```bash
DURATION_SECS=600 EPISODES=5 ROUNDS=100 BATCH=5 ./trainOvernight.sh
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

Env overrides: `DURATION_HOURS` (or `DURATION_SECS` for short tests), `EPISODES`, `ROUNDS`, `BATCH`, `MODEL`, `SEED_MODEL`, `MAX_CONSECUTIVE_FAILURES`, `STARTUP_RETRIES` (default **5**).  
Logs: `logs/train-overnight-YYYYMMDD.log`. PID file: `logs/train-overnight.pid`.

One-shot chunk without the loop (useful for debugging):

```bash
sbt "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --episodes 2 --rounds 10 --batch 2"
# or, after assembly (jar path matches `scalaVersion` / `version` in build.sbt):
java -Xmx16G -Dorg.bytedeco.javacpp.nopointergc=true \
  -Dorg.bytedeco.javacpp.maxbytes=8G -Dorg.bytedeco.javacpp.maxphysicalbytes=24G \
  --enable-native-access=ALL-UNNAMED \
  -jar target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar \
  train --episodes 5 --rounds 25 --batch 5
```

## Morning: use the trained weights in Sabaki/GTP

GTP prefers `model_size_<size>_layers_<n>_trained.storch` when present (overnight output),
so Sabaki should pick up new weights after a restart with no copy step. Confirm in the console:
`[ScalphaGoEngine] loading models/model_size_9_layers_3_trained.storch`.

To pin the shipped name instead:

```bash
cp models/model_size_9_layers_3.storch models/model_size_9_layers_3.storch.bak
cp models/model_size_9_layers_3_trained.storch models/model_size_9_layers_3.storch
```

## Failure cheat-sheet

| Symptom | Meaning | What to do |
|---------|---------|------------|
| `exit 137` | SIGKILL (often native memory) | Lower `EPISODES` / `ROUNDS`; close other JVMs; keep chunked restarts |
| `SIGSEGV` / exit 134 / Abort trap 6 | Known flaky LibTorch crash (often at JVM *startup*) | Script quiet-retries up to `STARTUP_RETRIES` (default 5) before counting a hard failure |
| Log stops after banner, no `Attempt … OK/FAILED` | Job/sleep killed the shell before it could log | Use Terminal + `caffeinate`; check `logs/train-overnight.pid` |
| No `episode N/M` lines | Old fat jar or hung process | `sbt assembly` then restart script |
