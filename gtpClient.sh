#!/usr/bin/env bash
# Sabaki / GTP launcher for the ScalphaGoZero fat jar (macOS / Linux).
# JavaCPP must disable Pointer GC before LibTorch loads or Dual-ResNet init can SIGSEGV.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
JAR="target/scala-3.6.4/ScalphaGoZero-assembly-1.2.0.jar"
if [[ ! -f "$JAR" ]]; then
  echo "Missing $JAR — run: sbt assembly" >&2
  exit 1
fi
# Optional Sabaki "arguments": e.g. --layers 3 --rounds 50
# stdout is GTP only; diagnostics go to stderr / output.log via the engine.
exec java \
  -Xms512M -Xmx4G \
  -Dorg.bytedeco.javacpp.nopointergc=true \
  -Dorg.bytedeco.javacpp.maxbytes=2G \
  -Dorg.bytedeco.javacpp.maxphysicalbytes=6G \
  -Dlog4j2.statusLoggerLevel=OFF \
  --enable-native-access=ALL-UNNAMED \
  -jar "$JAR" gtp "$@"
