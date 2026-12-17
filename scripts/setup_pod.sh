#!/usr/bin/env bash
# One-time (and repeatable) Python setup on a RunPod pod.
#
#   bash scripts/setup_pod.sh            # create or repair /workspace/venv, install, verify
#   FRESH=1 bash scripts/setup_pod.sh    # delete the venv and build it again from scratch
#
# Safe to run again at any time (after a pod restart, a git pull, an import error).
# It does not touch data/, runs/, adapters/ or the databases.
set -uo pipefail

VENV=${VENV:-/workspace/venv}
ENV_SH=${ENV_SH:-/workspace/env.sh}
REPO=$(cd "$(dirname "$0")/.." && pwd)
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export USE_HUB_KERNELS=0
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/workspace/pip_cache}   # survives restarts, saves downloads
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR"

# leave any active venv so we start from the system python
if [ -n "${VIRTUAL_ENV:-}" ]; then
  PATH=$(echo "$PATH" | tr ':' '\n' | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd: -)
  unset VIRTUAL_ENV
fi
SYS_PY=$(command -v python3 || command -v python)
echo "system python: $SYS_PY ($($SYS_PY --version 2>&1))"

# --- 1. venv -----------------------------------------------------------------
if [ "${FRESH:-0}" = 1 ] && [ -d "$VENV" ]; then
  echo "removing $VENV"
  rm -rf "$VENV"
fi
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c "import sys" 2>/dev/null; then
  echo "$VENV is broken (python moved or changed), rebuilding"
  rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/python" ]; then
  # --system-site-packages: reuse the pod template's CUDA-matched torch
  "$SYS_PY" -m venv --system-site-packages "$VENV" || {
    echo "venv creation failed; try: apt-get update && apt-get install -y python3-venv"; exit 1; }
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip setuptools wheel

# --- 2. torch ----------------------------------------------------------------
if python -c "import torch" 2>/dev/null; then
  echo "torch $(python -c 'import torch; print(torch.__version__)') (from the pod image)"
else
  echo "no torch in the pod image: installing it into the venv (a few GB)"
  python -m pip install torch || { echo "torch install failed"; exit 1; }
fi

# --- 3. this project and its extras ------------------------------------------
cd "$REPO"
python -m pip install -e ".[exec,train,infer,stats,dev]" ipykernel || {
  echo "pip install failed: scroll up for the first error"; exit 1; }
# the optional 'kernels' package fetches CUDA kernels from the Hub (HTTP 429 errors)
python -m pip uninstall -y -q kernels 2>/dev/null || true
python -m ipykernel install --user --name nl2xq --display-name "nl2xq (venv)" >/dev/null

# --- 4. /workspace/env.sh (existing lines, e.g. API keys, are kept) ----------
touch "$ENV_SH"
add() { grep -qxF "$1" "$ENV_SH" || echo "$1" >> "$ENV_SH"; }
add "source $VENV/bin/activate"
add "export HF_HOME=/workspace/hf_cache"
add "export PIP_CACHE_DIR=/workspace/pip_cache"
add "export USE_HUB_KERNELS=0"
add "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
grep -q "^export MONGO_URI=" "$ENV_SH" || add "export MONGO_URI=mongodb://localhost:27017"
grep -q "^export ES_HOSTS=" "$ENV_SH" || add "export ES_HOSTS=http://localhost:9200"
add "cd $REPO"
echo "env.sh: $ENV_SH"

# --- 5. verify ---------------------------------------------------------------
echo
echo "=== import check"
python - <<'EOF'
import importlib
mods = ["torch", "transformers", "peft", "accelerate", "datasets", "bitsandbytes", "sqlglot", "numpy",
        "pymongo", "mongomock", "elasticsearch", "neo4j", "rdflib", "openai", "scipy", "matplotlib",
        "nl2xq.cli", "nl2xq.experiments.runner", "nl2xq.training.lora", "nl2xq.eval.charts"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok    {m:28s} {getattr(mod, '__version__', '')}")
    except Exception as e:                      # noqa: BLE001 - report everything
        bad.append(m)
        print(f"  FAIL  {m:28s} {type(e).__name__}: {e}")
import torch
print(f"  CUDA available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)"
         if torch.cuda.is_available() else " -> no GPU visible: check the pod"))
if bad:
    print("\nsome imports failed: send the FAIL lines above")
    raise SystemExit(1)
EOF
ok=$?
command -v nl2xq >/dev/null && echo "  nl2xq command: $(command -v nl2xq)"

echo
echo "=== quick tests"
python -m pytest -q -x 2>&1 | tail -2

echo
if [ $ok = 0 ]; then
  echo "done. In every new terminal or tmux window run:  source $ENV_SH"
else
  echo "setup finished with import errors (see FAIL lines)."
fi
exit $ok
