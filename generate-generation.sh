#!/usr/bin/env bash
# One gated generation. Git Bash on Windows. Does not call trainOvernight.
set -u
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1

PARENT="${PARENT:-models/model_size_9_layers_3.storch}"
CANDIDATE="${CANDIDATE:-models/model_size_9_layers_3_candidate.storch}"
GAMES="${GAMES:-256}"
STEPS="${STEPS:-100}"
MINIBATCH="${MINIBATCH:-512}"
ROUNDS="${ROUNDS:-100}"
EVAL_GAMES="${EVAL_GAMES:-40}"
PROMOTE_WINS="${PROMOTE_WINS:-26}"
REJECTS_FILE=logs/generation-rejects

mkdir -p logs models/promoted
if [[ -f "$REJECTS_FILE" ]]; then
  REJECTS="$(tr -d '[:space:]' < "$REJECTS_FILE")"
else
  REJECTS=0
fi
if [[ "${REJECTS}" -ge 2 ]]; then
  echo "Two generations were already rejected. Stopping."
  exit 3
fi

echo "parent=$PARENT"
echo "candidate=$CANDIDATE"
echo "games=$GAMES steps=$STEPS minibatch=$MINIBATCH rounds=$ROUNDS"

sbt -Dscalphago.cuda=true "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero generate --parent ${PARENT} --candidate ${CANDIDATE} --games ${GAMES} --steps ${STEPS} --minibatch ${MINIBATCH} --rounds ${ROUNDS} --parallel-games 8 --eval-batch 16 --seed 1" \
  | tee logs/generation-train.log
if ! grep -q "generate result=loss-dropped" logs/generation-train.log; then
  echo "Loss did not fall, or generate did not finish. No eval."
  exit 2
fi
if ! grep -q "java=17.0.6" logs/generation-train.log; then
  echo "Expected the forked JVM to be 17.0.6. See logs/generation-train.log."
  exit 4
fi
if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "SKIP_EVAL=1, not playing the 40 games."
  exit 0
fi

sbt -Dscalphago.cuda=true "runMain org.deeplearning4j.scalphagozero.app.ScalphaGoZero eval --challenger ${CANDIDATE} --opponent ${PARENT} --games ${EVAL_GAMES} --rounds ${ROUNDS} --seed 1" \
  | tee logs/generation-eval.log
WINS="$(sed -n 's/.*challengerWins=\([0-9][0-9]*\)\/.*/\1/p' logs/generation-eval.log | tail -n 1)"
if [[ -z "${WINS}" ]]; then
  echo "Eval did not print challengerWins. See logs/generation-eval.log."
  exit 1
fi
echo "challengerWins=${WINS}/${EVAL_GAMES}"

if [[ "${WINS}" -ge "${PROMOTE_WINS}" ]]; then
  STAMP="$(date -u +%Y%m%d-%H%M%S)"
  DEST="models/promoted/gen-${STAMP}.storch"
  cp "${CANDIDATE}" "${DEST}"
  echo 0 > "${REJECTS_FILE}"
  echo "Promoted to ${DEST}"
  echo "Next parent: PARENT=${DEST} bash generate-generation.sh"
else
  REJECTS="$((REJECTS + 1))"
  echo "${REJECTS}" > "${REJECTS_FILE}"
  rm -f "${CANDIDATE}"
  echo "Rejected ${WINS}/${EVAL_GAMES}. Consecutive rejects=${REJECTS}."
fi