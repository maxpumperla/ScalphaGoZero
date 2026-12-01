@echo off
setlocal EnableExtensions EnableDelayedExpansion
REM Chunked 9x9 self-play with a fresh JVM each chunk.
REM
REM Build the jar first (GPU natives on this PC):
REM   sbt -Dscalphago.cuda=true assembly
REM Point JAVA_HOME at Temurin / OpenJDK 21.
REM Do not set SCALPHAGO_DEVICE. auto uses CUDA when the GPU jar is on the
REM classpath and stays on CPU otherwise.
REM A jar built with -Dscalphago.cuda=true also needs:
REM   set JAVACPP_PLATFORM_EXTENSION=-gpu
REM
REM Env: DURATION_HOURS or DURATION_SECS, EPISODES, ROUNDS, BATCH,
REM      EVAL_BATCH (default 8), PARALLEL_GAMES (default 4),
REM      BOARD_SIZE, BLOCKS, MODEL, SEED_MODEL, SEED,
REM      MAX_CONSECUTIVE_FAILURES, STARTUP_RETRIES.

cd /d "%~dp0"

if not defined DURATION_HOURS set DURATION_HOURS=6
if not defined EPISODES set EPISODES=10
if not defined ROUNDS set ROUNDS=50
if not defined BATCH set BATCH=5
if not defined EVAL_BATCH set EVAL_BATCH=8
if not defined PARALLEL_GAMES set PARALLEL_GAMES=4
if not defined BOARD_SIZE set BOARD_SIZE=9
if not defined BLOCKS set BLOCKS=3
if not defined MODEL set MODEL=models/model_size_9_layers_3_trained.storch
if not defined SEED_MODEL set SEED_MODEL=models/model_size_9_layers_3.storch
if not defined SEED set SEED=1
if not defined MAX_CONSECUTIVE_FAILURES set MAX_CONSECUTIVE_FAILURES=5
if not defined RETRY_SLEEP_SEC set RETRY_SLEEP_SEC=15
if not defined STARTUP_RETRIES set STARTUP_RETRIES=5
if not defined STARTUP_RETRY_SLEEP_SEC set STARTUP_RETRY_SLEEP_SEC=2

set JAR=target\scala-3.6.4\ScalphaGoZero-assembly-1.2.0.jar
set OK_SENTINEL=logs\last-train-chunk.ok
if defined JAVA_HOME (
  set "JAVA_BIN=%JAVA_HOME%\bin\java.exe"
) else (
  set JAVA_BIN=java
)

if not exist logs mkdir logs
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set DAY=%%i
set LOG=logs\train-overnight-%DAY%.log

for /f %%i in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set START=%%i
if defined DURATION_SECS (
  set /a DEADLINE=START+DURATION_SECS
) else (
  set /a DEADLINE=START+DURATION_HOURS*3600
)

set ATTEMPT=0
set OK_CHUNKS=0
set FAILURES=0
set STARTUP_CRASHES=0

call :log "Overnight train start episodes/chunk=%EPISODES% rounds=%ROUNDS% batch=%BATCH% evalBatch=%EVAL_BATCH% parallelGames=%PARALLEL_GAMES% model=%MODEL%"
call :log "java=%JAVA_BIN% startup_retries=%STARTUP_RETRIES%"

:loop
for /f %%i in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set NOW=%%i
if !NOW! GEQ %DEADLINE% (
  call :log "Deadline reached after !OK_CHUNKS! successful chunk(s). Stopping."
  goto :done
)

set /a ATTEMPT+=1
set /a REMAINING=DEADLINE-NOW
call :log "=== Chunk !ATTEMPT! starting (!REMAINING!s until deadline; ok_chunks=!OK_CHUNKS!) ==="

set CHUNK_OK=0
set LAST_EC=1
set TRY=1
:retry
for /f %%i in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set NOW=%%i
if !NOW! GEQ %DEADLINE% goto :after_tries

if not exist "%LOG%" type nul > "%LOG%"
for %%A in ("%LOG%") do set BEFORE=%%~zA
set "NATIVE_EXT_FLAG="
if defined JAVACPP_PLATFORM_EXTENSION set "NATIVE_EXT_FLAG=-Dorg.bytedeco.javacpp.platform.extension=%JAVACPP_PLATFORM_EXTENSION%"
if exist "%JAR%" (
  "%JAVA_BIN%" -Xms4G -Xmx16G -Dorg.bytedeco.javacpp.nopointergc=true -Dorg.bytedeco.javacpp.maxbytes=8G -Dorg.bytedeco.javacpp.maxphysicalbytes=24G !NATIVE_EXT_FLAG! -Dlog4j2.statusLoggerLevel=OFF --enable-native-access=ALL-UNNAMED --add-opens=java.base/java.util=ALL-UNNAMED --add-opens=java.base/java.lang=ALL-UNNAMED --add-opens=java.base/java.lang.reflect=ALL-UNNAMED --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED -jar "%JAR%" train --board-size %BOARD_SIZE% --blocks %BLOCKS% --rounds %ROUNDS% --episodes %EPISODES% --batch %BATCH% --eval-batch %EVAL_BATCH% --parallel-games %PARALLEL_GAMES% --model "%MODEL%" --seed-model "%SEED_MODEL%" --seed %SEED% >> "%LOG%" 2>&1
) else (
  sbt -batch "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero train --board-size %BOARD_SIZE% --blocks %BLOCKS% --rounds %ROUNDS% --episodes %EPISODES% --batch %BATCH% --eval-batch %EVAL_BATCH% --parallel-games %PARALLEL_GAMES% --model %MODEL% --seed-model %SEED_MODEL% --seed %SEED%" >> "%LOG%" 2>&1
)
set LAST_EC=!ERRORLEVEL!

set CHUNK_OK=0
if !LAST_EC! EQU 0 set CHUNK_OK=1
if exist "%OK_SENTINEL%" set CHUNK_OK=1
powershell -NoProfile -Command "$p=$env:LOG; $b=[int]$env:BEFORE; $bytes=[IO.File]::ReadAllBytes($p); if ($bytes.Length -gt $b) { $t=[Text.Encoding]::Default.GetString($bytes,$b,$bytes.Length-$b); if ($t -match 'train chunk done:') { exit 0 } }; exit 1"
if !ERRORLEVEL! EQU 0 set CHUNK_OK=1

if !CHUNK_OK! EQU 1 goto :chunk_ok

if !LAST_EC! EQU 133 goto :native
if !LAST_EC! EQU 134 goto :native
if !LAST_EC! EQU 136 goto :native
if !LAST_EC! EQU 139 goto :native
goto :after_tries

:native
set /a STARTUP_CRASHES+=1
if !TRY! LSS %STARTUP_RETRIES% (
  call :log "  native startup crash (exit !LAST_EC!), quiet retry !TRY!/%STARTUP_RETRIES%..."
  powershell -NoProfile -Command "Start-Sleep -Seconds %STARTUP_RETRY_SLEEP_SEC%"
  set /a TRY+=1
  goto :retry
)

:after_tries
if !CHUNK_OK! EQU 1 goto :chunk_ok
set /a FAILURES+=1
call :log "Chunk !ATTEMPT! FAILED (exit !LAST_EC!) after !TRY! JVM try(s). consecutive_failures=!FAILURES!/%MAX_CONSECUTIVE_FAILURES%"
if !FAILURES! GEQ %MAX_CONSECUTIVE_FAILURES% (
  call :log "Aborting: too many consecutive hard failures."
  exit /b 1
)
powershell -NoProfile -Command "Start-Sleep -Seconds %RETRY_SLEEP_SEC%"
goto :loop

:chunk_ok
set FAILURES=0
set /a OK_CHUNKS+=1
call :log "Chunk !ATTEMPT! OK. Model: %MODEL%"
goto :loop

:done
call :log "Overnight train finished (!OK_CHUNKS! chunks, !STARTUP_CRASHES! startup crashes). Use %MODEL%."
exit /b 0

:log
echo [%DATE% %TIME%] %~1
echo [%DATE% %TIME%] %~1>> "%LOG%"
exit /b 0
