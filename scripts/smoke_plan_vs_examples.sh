#!/usr/bin/env bash
# MQL ablation: does the gain of the two-stage method come from the plan or from the examples?
#
#   bash scripts/smoke_plan_vs_examples.sh             # k=0 and k=50, seed 0, 100 test questions
#   LIMIT=0 bash scripts/smoke_plan_vs_examples.sh     # full test set
#   SEEDS="0 1 2" LIMIT=0 bash scripts/smoke_plan_vs_examples.sh
#
# Runs configs/mql_plan_vs_examples.json. Every cell uses the same stage-2 prompt and
# differs from its neighbour in one thing:
#
#                  no examples    examples by question    examples by plan
#   plan hidden    zero_shot      ex_by_question          ex_by_plan
#   plan shown     plan_only      plan+ex_by_question     plan+ex_by_plan  (= two-stage template)
#
# plus fewshot_qsim (4 shots, the usual few-shot prompt) for reference. The planner
# runs once (in plan+ex_by_plan); the other cells reuse its plans. Resumable: run
# the script again after an interruption.
set -uo pipefail

LIMIT=${LIMIT:-100}
SEEDS=${SEEDS:-0}
CONFIG=configs/mql_plan_vs_examples.json

[ -f /workspace/env.sh ] && source /workspace/env.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export NL2XQ_LOAD_IN_4BIT=${NL2XQ_LOAD_IN_4BIT:-1}        # same 4-bit model as the adapters were trained with

if ! python -c "import torch" 2>/dev/null; then
  echo "ERROR: python cannot import torch: run  source /workspace/env.sh  (or  bash scripts/setup_pod.sh)"
  exit 1
fi
command -v nl2xq >/dev/null || { echo "ERROR: nl2xq not found: bash scripts/setup_pod.sh"; exit 1; }
[ -d adapters/planner_cot ] || echo "WARNING: adapters/planner_cot not found: the plan cells will fail"

if [ "$LIMIT" = 0 ]; then SUFFIX=""; LIMIT_ARGS=(); else SUFFIX="_limit${LIMIT}"; LIMIT_ARGS=(--limit "$LIMIT"); fi
RUNS=runs/mql_plan_vs_examples${SUFFIX}
OUT=outputs/plan_vs_examples${SUFFIX}
mkdir -p "$OUT"
t0=$SECONDS

# shellcheck disable=SC2086
nl2xq run --config "$CONFIG" --ks 0 50 --seeds $SEEDS "${LIMIT_ARGS[@]}" 2>&1 | tee -a "$OUT/run.log"
status=${PIPESTATUS[0]}

nl2xq charts --runs "$RUNS" --out "$OUT/charts" --k 50 --reference "plan+ex_by_plan" 2>&1 | tee -a "$OUT/run.log"
nl2xq report --runs "$RUNS" --reference "plan+ex_by_plan" --output "$OUT/report_vs_two_stage.md" >/dev/null
nl2xq report --runs "$RUNS" --reference "fewshot_qsim" --output "$OUT/report_vs_fewshot.md" >/dev/null

echo
echo "=== done in $(( (SECONDS - t0) / 60 )) min (nl2xq run exit code $status)"
echo "charts:  $OUT/charts   (plan_vs_examples_k50.png is the main one)"
echo "reports: $OUT/report_vs_two_stage.md  $OUT/report_vs_fewshot.md"
