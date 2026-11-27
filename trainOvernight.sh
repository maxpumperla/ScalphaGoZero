#!/usr/bin/env bash
# Chunked 9x9 self-play with a fresh JVM each chunk (avoids native OOM / SIGKILL wiping a night).
#
# Defaults are intentionally modest so each chunk finishes and checkpoints often:
#   10 episodes × 50 MCTS, batch 5, 6 hours → models/model_size_9_layers_3_trained.storch
#
# Short test (about 30–60 minutes of wall clock depending on machine):
#   DURATION_HOURS=1 EPISODES=5 ROUNDS=25 ./trainOvernight.sh
#
# Recommended: run from Terminal.app (not an IDE console), prevent sleep:
#   caffeinate -dims ./trainOvernight.sh
# Or let this script wrap itself in caffeinate when available.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Re-exec under caffeinate so macOS sleep does not freeze/kill the job mid-chunk.
if [[ "${SCALPHAGO_CAFFEINATED:-0}" != "1" ]] && command -v caffeinate >/dev/null 2>&1; then
  export SCALPHAGO_CAFFEINATED=1
  exec caffeinate -dims "$0" "$@"
fi

DURATION_HOURS="${DURATION_HOURS:-6}"
# Optional override for short tests, e.g. DURATION_SECS=180 (takes precedence over DURATION_HOURS).
DURATION_SECS="${DURATION_SECS:-}"
# Smaller chunks than 50: a 50-episode 9x9×50-MCTS JVM often dies (exit 137) before first save.
EPISODES="${EPISODES:-10}"
ROUNDS="${ROUNDS:-50}"
BATCH="${BATCH:-5}"
BOARD_SIZE="${BOARD_SIZE:-9}"
BLOCKS="${BLOCKS:-3}"
MODEL="${MODEL:-models/model_size_9_layers_3_trained.storch}"
SEED_MODEL="${SEED_MODEL:-models/model_size_9_layers_3.storch}"
SEED="${SEED:-1}"
MAX_CONSECUTIVE_FAILURES="${MAX_CONSECUTIVE_FAILURES:-3}"
RETRY_SLEEP_SEC="${RETRY_SLEEP_SEC:-15}"

JAR="target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar"
# Prefer Temurin/OpenJDK 21 when available — JDK 25 has been flakier with LibTorch natives here.
if [[ -n "${JAVA_HOME:-}" && -x "${JAVA_HOME}/bin/java" ]]; then
  JAVA_BIN="${JAVA_HOME}/bin/java"
elif [[ -x /Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java ]]; then
  JAVA_BIN="/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java"
else
  JAVA_BIN="java"
fi

mkdir -p logs
LOG="logs/train-overnight-$(date +%Y%m%d).log"
PID_FILE="logs/train-overnight.pid"

JAVA_FLAGS=(
  -Xms4G -Xmx16G
  -Dorg.bytedeco.javacpp.nopointergc=true
  -Dorg.bytedeco.javacpp.maxbytes=8G
  -Dorg.bytedeco.javacpp.maxphysicalbytes=24G
  -Dlog4j2.statusLoggerLevel=OFF
  --enable-native-access=ALL-UNNAMED
  --add-opens=java.base/java.util=ALL-UNNAMED
  --add-opens=java.base/java.lang=ALL-UNNAMED
  --add-opens=java.base/java.lang.reflect=ALL-UNNAMED
  --add-opens=java.base/java.nio=ALL-UNNAMED
  --add-opens=java.base/sun.nio.ch=ALL-UNNAMED
)

TRAIN_ARGS=(
  train
  --board-size "$BOARD_SIZE"
  --blocks "$BLOCKS"
  --rounds "$ROUNDS"
  --episodes "$EPISODES"
  --batch "$BATCH"
  --model "$MODEL"
  --seed-model "$SEED_MODEL"
  --seed "$SEED"
)

start_epoch="$(date +%s)"
if [[ -n "$DURATION_SECS" ]]; then
  deadline=$((start_epoch + DURATION_SECS))
else
  deadline=$((start_epoch + DURATION_HOURS * 3600))
fi
attempt=0
ok_chunks=0
failures=0

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  # Line-buffer to both the log file and stdout (so nohup/tail -f stay current).
  echo "$msg" | tee -a "$LOG"
}

cleanup() {
  local ec=$?
  log "trainOvernight exiting (code=${ec}) ok_chunks=${ok_chunks} attempts=${attempt}"
  rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'log "Caught SIGINT"; exit 130' INT
trap 'log "Caught SIGTERM"; exit 143' TERM

echo $$ >"$PID_FILE"

run_chunk() {
  if [[ -f "$JAR" ]]; then
    "$JAVA_BIN" "${JAVA_FLAGS[@]}" -jar "$JAR" "${TRAIN_ARGS[@]}"
  else
    sbt -batch "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --board-size ${BOARD_SIZE} --blocks ${BLOCKS} --rounds ${ROUNDS} --episodes ${EPISODES} --batch ${BATCH} --model ${MODEL} --seed-model ${SEED_MODEL} --seed ${SEED}"
  fi
}

if [[ -n "$DURATION_SECS" ]]; then
  log "Overnight train start: duration=${DURATION_SECS}s episodes/chunk=${EPISODES} rounds=${ROUNDS} batch=${BATCH} model=${MODEL}"
else
  log "Overnight train start: duration=${DURATION_HOURS}h episodes/chunk=${EPISODES} rounds=${ROUNDS} batch=${BATCH} model=${MODEL}"
fi
log "Deadline: $(date -r "$deadline" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d "@$deadline" '+%Y-%m-%d %H:%M:%S')"
log "pid=$$ caffeinated=${SCALPHAGO_CAFFEINATED:-0} java=${JAVA_BIN}"
if [[ -f "$JAR" ]]; then
  log "Using fat jar: $JAR"
else
  log "Fat jar missing ($JAR); using sbt runMain (run 'sbt assembly' for faster chunks)"
fi

while true; do
  now="$(date +%s)"
  if (( now >= deadline )); then
    log "Deadline reached after ${ok_chunks} successful chunk(s) (${attempt} attempts). Stopping."
    break
  fi

  attempt=$((attempt + 1))
  remaining=$((deadline - now))
  log "=== Attempt ${attempt} starting (${remaining}s until deadline; ok_chunks=${ok_chunks}) ==="

  log_lines_before="$(wc -l <"$LOG" | tr -d ' ')"

  set +e
  # Prefer line-buffered Java so episode heartbeats show up promptly under tee/tail -f.
  if [[ -f "$JAR" ]] && command -v stdbuf >/dev/null 2>&1; then
    stdbuf -oL -eL "$JAVA_BIN" "${JAVA_FLAGS[@]}" -jar "$JAR" "${TRAIN_ARGS[@]}" >>"$LOG" 2>&1
    ec=$?
  else
    run_chunk >>"$LOG" 2>&1
    ec=$?
  fi
  set -e

  # Success if clean exit, or checkpoint finished before a known native teardown crash (134/SIGSEGV).
  # Use grep (not rg) so macOS Terminal works without ripgrep on PATH.
  chunk_done=0
  if tail -n +"$((log_lines_before + 1))" "$LOG" | grep -q '^train chunk done:'; then
    chunk_done=1
  fi

  if [[ $ec -eq 0 || $chunk_done -eq 1 ]]; then
    failures=0
    ok_chunks=$((ok_chunks + 1))
    if [[ $ec -ne 0 && $chunk_done -eq 1 ]]; then
      log "Attempt ${attempt} OK (checkpoint done; process exit ${ec} ignored — native teardown crash). Model: ${MODEL}"
    else
      log "Attempt ${attempt} OK (exit ${ec}). Model: ${MODEL}"
    fi
  else
    failures=$((failures + 1))
    log "Attempt ${attempt} FAILED (exit ${ec}). consecutive_failures=${failures}/${MAX_CONSECUTIVE_FAILURES}"
    if [[ $ec -eq 137 ]]; then
      log "Hint: exit 137 = SIGKILL (often native OOM). Try EPISODES=5 ROUNDS=25 or fewer concurrent Java processes."
    fi
    if (( failures >= MAX_CONSECUTIVE_FAILURES )); then
      log "Aborting: too many consecutive failures."
      exit 1
    fi
    log "Sleeping ${RETRY_SLEEP_SEC}s before retry..."
    sleep "$RETRY_SLEEP_SEC"
  fi
done

log "Overnight train finished (${ok_chunks} chunks). Use ${MODEL} (copy over GTP path in the morning if desired)."
exit 0
