#!/usr/bin/env bash
# Chunked 9x9 self-play with a fresh JVM each chunk (avoids native OOM / SIGKILL wiping a night).
#
# Defaults are intentionally modest so each chunk finishes and checkpoints often:
#   10 episodes × 50 MCTS, batch 5, 6 hours → models/model_size_9_layers_3_trained.storch
#
# Heap/native caps default low enough to coexist with a busy desktop (was -Xmx16G /
# maxphysicalbytes=24G, which could grow past 30G RSS and trigger exit-137 jetsam):
#   JAVA_XMS=512m JAVA_XMX=4G JAVACPP_MAX_BYTES=4G JAVACPP_MAX_PHYSICAL=8G
# Java: prefers Temurin 21 (even if JAVA_HOME is 25+); override with SCALPHAGO_JAVA=/path/to/java
#
# Clean restart (wipe polluted _trained, consistent high MCTS — see docs/overnight-training.md):
#   cp models/model_size_9_layers_3.storch models/model_size_9_layers_3_trained.storch
#   DURATION_HOURS=8 EPISODES=5 ROUNDS=100 BATCH=1 ./trainOvernight.sh
#
# Do not mix low ROUNDS (5/25) smoke into the same _trained file you evaluate.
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
MAX_CONSECUTIVE_FAILURES="${MAX_CONSECUTIVE_FAILURES:-5}"
RETRY_SLEEP_SEC="${RETRY_SLEEP_SEC:-15}"
# Longer pause after jetsam (137) so swap can recover before the next chunk.
OOM_RETRY_SLEEP_SEC="${OOM_RETRY_SLEEP_SEC:-60}"
# LibTorch often Abort/SIGSEGVs at JVM startup; retry quietly before counting a real failure.
STARTUP_RETRIES="${STARTUP_RETRIES:-5}"
STARTUP_RETRY_SLEEP_SEC="${STARTUP_RETRY_SLEEP_SEC:-2}"

# JVM / LibTorch memory — override if you have headroom (e.g. JAVA_XMX=8G JAVACPP_MAX_PHYSICAL=12G).
JAVA_XMS="${JAVA_XMS:-512m}"
JAVA_XMX="${JAVA_XMX:-4G}"
JAVACPP_MAX_BYTES="${JAVACPP_MAX_BYTES:-4G}"
JAVACPP_MAX_PHYSICAL="${JAVACPP_MAX_PHYSICAL:-8G}"

JAR="target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar"
OK_SENTINEL="logs/last-train-chunk.ok"
TEMURIN21="/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java"

# Resolve java major version (e.g. 21) from a java binary; empty on failure.
java_major() {
  local bin=$1
  "$bin" -version 2>&1 | head -1 | sed -nE 's/.* version "([0-9]+).*/\1/p'
}

# Prefer Temurin 21 for LibTorch stability. Explicit SCALPHAGO_JAVA always wins.
# JAVA_HOME is used only when it is major version 21 (shell JAVA_HOME=25 was skipping Temurin 21).
if [[ -n "${SCALPHAGO_JAVA:-}" && -x "${SCALPHAGO_JAVA}" ]]; then
  JAVA_BIN="${SCALPHAGO_JAVA}"
elif [[ -x "$TEMURIN21" ]]; then
  JAVA_BIN="$TEMURIN21"
elif [[ -n "${JAVA_HOME:-}" && -x "${JAVA_HOME}/bin/java" ]] && [[ "$(java_major "${JAVA_HOME}/bin/java")" == "21" ]]; then
  JAVA_BIN="${JAVA_HOME}/bin/java"
elif [[ -n "${JAVA_HOME:-}" && -x "${JAVA_HOME}/bin/java" ]]; then
  JAVA_BIN="${JAVA_HOME}/bin/java"
else
  JAVA_BIN="java"
fi

mkdir -p logs
LOG="logs/train-overnight-$(date +%Y%m%d).log"
PID_FILE="logs/train-overnight.pid"

JAVA_FLAGS=(
  -Xms"${JAVA_XMS}" -Xmx"${JAVA_XMX}"
  -Dorg.bytedeco.javacpp.nopointergc=true
  -Dorg.bytedeco.javacpp.maxbytes="${JAVACPP_MAX_BYTES}"
  -Dorg.bytedeco.javacpp.maxphysicalbytes="${JAVACPP_MAX_PHYSICAL}"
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
startup_crashes=0

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$LOG"
}

cleanup() {
  local ec=$?
  log "trainOvernight exiting (code=${ec}) ok_chunks=${ok_chunks} attempts=${attempt} startup_crashes=${startup_crashes}"
  rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'log "Caught SIGINT"; exit 130' INT
trap 'log "Caught SIGTERM"; exit 143' TERM

echo $$ >"$PID_FILE"

is_native_crash_exit() {
  case "$1" in
    133|134|136|139) return 0 ;; # Trace/BPT, Abort, SIGBUS-ish, SIGSEGV
    *) return 1 ;;
  esac
}

run_java_once() {
  rm -f "$OK_SENTINEL"
  if [[ -f "$JAR" ]]; then
    # Avoid stdbuf: on some Macs bash prints noisy "Abort trap" attributed to stdbuf
    # even though the fault is inside LibTorch. Scala already flushes progress lines.
    "$JAVA_BIN" "${JAVA_FLAGS[@]}" -jar "$JAR" "${TRAIN_ARGS[@]}" >>"$LOG" 2>&1
  else
    sbt -batch "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --board-size ${BOARD_SIZE} --blocks ${BLOCKS} --rounds ${ROUNDS} --episodes ${EPISODES} --batch ${BATCH} --model ${MODEL} --seed-model ${SEED_MODEL} --seed ${SEED}" >>"$LOG" 2>&1
  fi
}

chunk_succeeded() {
  local ec=$1
  local log_lines_before=$2
  if [[ $ec -eq 0 ]]; then
    return 0
  fi
  if [[ -f "$OK_SENTINEL" ]]; then
    return 0
  fi
  if tail -n +"$((log_lines_before + 1))" "$LOG" 2>/dev/null | grep -q '^train chunk done:'; then
    return 0
  fi
  return 1
}

if [[ -n "$DURATION_SECS" ]]; then
  log "Overnight train start: duration=${DURATION_SECS}s episodes/chunk=${EPISODES} rounds=${ROUNDS} batch=${BATCH} model=${MODEL}"
else
  log "Overnight train start: duration=${DURATION_HOURS}h episodes/chunk=${EPISODES} rounds=${ROUNDS} batch=${BATCH} model=${MODEL}"
fi
log "Deadline: $(date -r "$deadline" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d "@$deadline" '+%Y-%m-%d %H:%M:%S')"
log "pid=$$ caffeinated=${SCALPHAGO_CAFFEINATED:-0} java=${JAVA_BIN} java_major=$(java_major "$JAVA_BIN") startup_retries=${STARTUP_RETRIES}"
log "jvm: -Xms${JAVA_XMS} -Xmx${JAVA_XMX} javacpp maxbytes=${JAVACPP_MAX_BYTES} maxphysical=${JAVACPP_MAX_PHYSICAL}"
if [[ -f "$JAR" ]]; then
  log "Using fat jar: $JAR"
else
  log "Fat jar missing ($JAR); using sbt runMain (run 'sbt assembly' for faster chunks)"
fi

while true; do
  now="$(date +%s)"
  if (( now >= deadline )); then
    log "Deadline reached after ${ok_chunks} successful chunk(s) (${attempt} attempts, ${startup_crashes} startup crashes). Stopping."
    break
  fi

  attempt=$((attempt + 1))
  remaining=$((deadline - now))
  log "=== Chunk ${attempt} starting (${remaining}s until deadline; ok_chunks=${ok_chunks}) ==="

  chunk_ok=0
  last_ec=1
  try=1
  while (( try <= STARTUP_RETRIES )); do
    now="$(date +%s)"
    if (( now >= deadline )); then
      break
    fi

    log_lines_before="$(wc -l <"$LOG" | tr -d ' ')"
    set +e
    run_java_once
    last_ec=$?
    set -e

    if chunk_succeeded "$last_ec" "$log_lines_before"; then
      chunk_ok=1
      break
    fi

    if is_native_crash_exit "$last_ec"; then
      startup_crashes=$((startup_crashes + 1))
      if (( try < STARTUP_RETRIES )); then
        log "  native startup crash (exit ${last_ec}), quiet retry ${try}/${STARTUP_RETRIES}..."
        sleep "$STARTUP_RETRY_SLEEP_SEC"
        try=$((try + 1))
        continue
      fi
    fi
    # Non-retryable failure, or startup retries exhausted.
    break
  done

  if [[ $chunk_ok -eq 1 ]]; then
    failures=0
    ok_chunks=$((ok_chunks + 1))
    if [[ $last_ec -ne 0 ]]; then
      log "Chunk ${attempt} OK (checkpoint done; process exit ${last_ec} ignored). Model: ${MODEL}"
    else
      log "Chunk ${attempt} OK. Model: ${MODEL}"
    fi
  else
    failures=$((failures + 1))
    log "Chunk ${attempt} FAILED (exit ${last_ec}) after ${try} JVM try(s). consecutive_failures=${failures}/${MAX_CONSECUTIVE_FAILURES}"
    sleep_sec=$RETRY_SLEEP_SEC
    if [[ $last_ec -eq 137 ]]; then
      sleep_sec=$OOM_RETRY_SLEEP_SEC
      log "Hint: exit 137 = SIGKILL (often native OOM / jetsam). Lower JAVA_XMX / JAVACPP_MAX_PHYSICAL, use BATCH=1, close IDE/Chrome; sleeping ${sleep_sec}s."
    fi
    if (( failures >= MAX_CONSECUTIVE_FAILURES )); then
      log "Aborting: too many consecutive hard failures."
      exit 1
    fi
    log "Sleeping ${sleep_sec}s before next chunk..."
    sleep "$sleep_sec"
  fi
done

log "Overnight train finished (${ok_chunks} chunks, ${startup_crashes} startup crashes). Use ${MODEL}."
exit 0
