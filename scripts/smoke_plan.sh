#!/usr/bin/env bash
# Run one k / seed for every language (planner part by default, or every method), then charts.
#
#   bash scripts/smoke_plan.sh                 # k=50, seed 0, 100 test questions
#   LIMIT=50 K=50 bash scripts/smoke_plan.sh   # smaller / other k
#   LIMIT=0 METHODS=all bash scripts/smoke_plan.sh   # every method, full test set (k=50, seed 0)
#
# LIMIT=0 uses the whole test set and writes to runs/<lang>_main (the real results
# folders, so later full runs skip what is done). METHODS=all runs every method of
# the configs: baselines, direct LoRA, seq FT, planner + template / LoRA customizer,
# self-consistency. Methods without k (zero-shot, SQL pivot) run at k=0.
#
#   LANGS="mql es" ABLATIONS=0 bash scripts/smoke_plan.sh   # some languages only
#
# Every step is resumable: if the pod stops, run the script again and finished
# runs are skipped. One failing step does not stop the others; the summary at
# the end says which failed and where its log is.
set -uo pipefail

LIMIT=${LIMIT:-100}
K=${K:-50}
SEED=${SEED:-0}
LANGS=${LANGS:-"mql es cypher"}
ABLATIONS=${ABLATIONS:-1}
METHODS=${METHODS:-"two_stage_template two_stage_lora self_consistency"}

# --- environment -----------------------------------------------------------
[ -f /workspace/env.sh ] && source /workspace/env.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

if ! python -c "import torch" 2>/dev/null; then
  echo "ERROR: python ($(command -v python)) cannot import torch."
  echo "  - activate the venv:  source /workspace/env.sh   (or: source /workspace/venv/bin/activate)"
  echo "  - the venv must see the pod's torch: it is created with --system-site-packages"
  echo "  - on a pod image without torch:  pip install torch"
  exit 1
fi
if ! command -v nl2xq >/dev/null; then
  echo "ERROR: nl2xq not found; run: pip install -e '.[train,stats]'"
  exit 1
fi
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

if [ "$LIMIT" = 0 ]; then SUFFIX=""; LIMIT_ARGS=(); else SUFFIX="_limit${LIMIT}"; LIMIT_ARGS=(--limit "$LIMIT"); fi
# shellcheck disable=SC2206
if [ "$METHODS" = all ]; then ONLY_ARGS=(); else ONLY_ARGS=(--only $METHODS); fi

LOG=outputs/runs_k${K}_s${SEED}${SUFFIX}
mkdir -p "$LOG"
declare -a SUMMARY=()

step() {   # step <name> <command...>
  local name=$1; shift
  local t0=$SECONDS
  echo
  echo "=== $(date '+%H:%M') $name  (log: $LOG/$name.log)"
  if "$@" 2>&1 | tee -a "$LOG/$name.log"; then
    SUMMARY+=("ok      $name  $(( (SECONDS - t0) / 60 )) min")
  else
    SUMMARY+=("FAILED  $name  $(( (SECONDS - t0) / 60 )) min  -> $LOG/$name.log")
  fi
}

# --- runs ------------------------------------------------------------------
for lang in $LANGS; do
  step "run_${lang}" nl2xq run --config "configs/${lang}_main.json" "${ONLY_ARGS[@]}" \
       --ks "$K" --seeds "$SEED" "${LIMIT_ARGS[@]}"
done
if [ "$ABLATIONS" = 1 ]; then
  step "ablations_mql" nl2xq run --config configs/mql_ablations.json --ks "$K" --seeds "$SEED" "${LIMIT_ARGS[@]}"
fi

# --- charts ----------------------------------------------------------------
dirs=()
for lang in $LANGS; do
  [ -d "runs/${lang}_main${SUFFIX}" ] && dirs+=("runs/${lang}_main${SUFFIX}")
done
REF=two_stage_lora
if ! ls runs/*_main"${SUFFIX}"/two_stage_lora/k"${K}"/s*/metrics.json >/dev/null 2>&1; then
  REF=two_stage_template            # customizer adapters not trained yet
fi
OUT=outputs/charts_k${K}_s${SEED}${SUFFIX}
if [ ${#dirs[@]} -gt 0 ]; then
  step charts nl2xq charts --runs "${dirs[@]}" --out "$OUT" --k "$K" --reference "$REF"
fi
if [ "$ABLATIONS" = 1 ] && [ -d "runs/mql_ablations${SUFFIX}" ]; then
  step charts_ablations nl2xq charts --runs "runs/mql_ablations${SUFFIX}" --out "$OUT/ablations" \
       --k "$K" --reference oracle_plan+template
fi

echo
echo "=== summary ($(( SECONDS / 60 )) min in total)"
printf '  %s\n' "${SUMMARY[@]}"
grep -h "skipped because their adapter" -A20 "$LOG"/*.log 2>/dev/null | grep -E "^\s+\S+ k=" | sort -u \
  | sed -E 's/^[[:space:]]+/  not trained: /'
echo "charts: $OUT"
