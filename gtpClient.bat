@echo off
REM Sabaki / GTP launcher for the ScalphaGoZero fat jar (Windows).
REM JavaCPP must disable Pointer GC before LibTorch loads or Dual-ResNet init can SIGSEGV.
cd /d "%~dp0"
if not exist "target\scala-3.6.4\ScalphaGoZero-assembly-1.2.0.jar" (
  echo Missing fat jar - run: sbt assembly
  exit /b 1
)
java -Xms512M -Xmx4G -Dorg.bytedeco.javacpp.nopointergc=true -Dorg.bytedeco.javacpp.maxbytes=2G -Dorg.bytedeco.javacpp.maxphysicalbytes=6G -Dlog4j2.statusLoggerLevel=OFF --enable-native-access=ALL-UNNAMED -jar target\scala-3.6.4\ScalphaGoZero-assembly-1.2.0.jar gtp %*
