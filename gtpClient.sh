#!/usr/bin/env bash
# Sabaki / GTP launcher for the ScalphaGoZero fat jar (macOS / Linux).
# JavaCPP must disable Pointer GC before LibTorch loads or Dual-ResNet init can SIGSEGV.
# Prefer Temurin/OpenJDK 21 — JDK 25+ has been crashing mid-genmove (JIT/LibTorch) on Apple Silicon.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
JAR="target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar"
if [[ ! -f "$JAR" ]]; then
  echo "Missing $JAR — run: sbt assembly" >&2
  exit 1
fi

# Prefer Temurin 21 even when JAVA_HOME points at 25/27 (those crash mid-genmove with LibTorch).
# Override with SCALPHAGO_JAVA=/path/to/java if needed.
if [[ -n "${SCALPHAGO_JAVA:-}" && -x "${SCALPHAGO_JAVA}" ]]; then
  JAVA_BIN="${SCALPHAGO_JAVA}"
elif [[ -x /Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java ]]; then
  JAVA_BIN="/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home/bin/java"
elif [[ -n "${JAVA_HOME:-}" && -x "${JAVA_HOME}/bin/java" ]]; then
  JAVA_BIN="${JAVA_HOME}/bin/java"
else
  JAVA_BIN="java"
fi
JAVA_VER_LINE="$($JAVA_BIN -version 2>&1 | head -1)"
echo "[gtpClient] using $JAVA_VER_LINE" >&2
# Warn only for major >= 22 (21.x is the supported line).
if echo "$JAVA_VER_LINE" | grep -Eq 'version "(1[89]|2[2-9]|[3-9][0-9])\.'; then
  echo "[gtpClient] WARNING: JDK 22+ (esp. 25/27) has SIGSEGV'd mid-genmove here. Install Temurin 21." >&2
fi

# Optional Sabaki "arguments": e.g. --layers 3 --rounds 50
# stdout is GTP only; diagnostics go to stderr / output.log via the engine.
exec "$JAVA_BIN" \
  -Xms512M -Xmx4G \
  -Dorg.bytedeco.javacpp.nopointergc=true \
  -Dorg.bytedeco.javacpp.maxbytes=2G \
  -Dorg.bytedeco.javacpp.maxphysicalbytes=6G \
  -Dlog4j2.statusLoggerLevel=OFF \
  --enable-native-access=ALL-UNNAMED \
  -jar "$JAR" gtp "$@"
