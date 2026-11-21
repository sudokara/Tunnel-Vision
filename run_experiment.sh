#!/usr/bin/env bash
# Run inside an allocated GPU node, or use --submit to request a Delta Slurm job.
# No judging is performed here. Python-only summaries are safe to run remotely.
set -euo pipefail

REPO_ROOT="${TV_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
LAUNCH_DIR="${TV_LAUNCH_DIR:-$PWD}"
QUESTIONS="${NUM_QUESTIONS:-200}"
RESPONSES="${NUM_RESPONSES:-2}"
PRECISION="${PRECISION:-bf16}"
PROMPT_VARIANT="${PROMPT_VARIANT:-base}"
MANIFEST_FILE=""
RUN_NAME="${RUN_NAME:-delta_a100_200_r2_bf16}"
DATA_ROOT="${DATA_ROOT:-${SCRATCH:-$REPO_ROOT}/tunnel-vision/data/unidoc}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-gpu}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
ACCOUNT="${DELTA_ACCOUNT:-}"
PARTITION="${DELTA_PARTITION:-gpuA100x4}"
WALLTIME="${WALLTIME:-12:00:00}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-32768}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
MAX_IMAGE_TOKENS="${MAX_IMAGE_TOKENS:-1024}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
SUBMIT=0
SETUP=0
PREPARE_ONLY=0
RETRY_FAILED=0
EXTRA=()
ORIGINAL_ARGS=("$@")

usage() {
  cat <<'EOF'
Usage: ./run_experiment.sh [options] [-- additional-inference-options]
  --submit                  Submit this script as a one-GPU Delta Slurm job
  --account ACCOUNT         Delta allocation (or DELTA_ACCOUNT)
  --partition NAME          Default gpuA100x4; gpuA40x4 is also supported
  --time HH:MM:SS           Slurm walltime; default 12:00:00
  --setup                   Create venv and install pinned CUDA dependencies
  --prepare-only            Fetch metadata/manifests/images without GPU inference
  --questions N             Default 200; the 50-question pilot is a nested subset
  --responses N             Default 2
  --precision bf16|fp16     Unquantized weights only
  --prompt-variant NAME     base (default), idis (literal excerpt), document_guided (adaptation)
  --manifest PATH           Reuse an exact saved manifest; overrides --questions and skips preparation
  --run-name NAME           Unique output directory name; default delta_a100_200_r2_bf16
  --data-root PATH          Dataset/manifests cache
  --results-root PATH       Parent of run directories
  --venv PATH               GPU environment; default .venv-gpu
  --max-context-tokens N    Default 32768; use 16384 for the T4 profile
  --max-new-tokens N        Default 8192
  --max-image-tokens N      Default 1024 per page
  --cpu-offload             Explicit CPU/disk layer offload, still unquantized
  --retry-failed            Retry recorded inference errors with the SAME configuration
  -h, --help                Show this help

Examples:
  ./run_experiment.sh --setup --prepare-only
  ./run_experiment.sh --submit --account YOUR_ACCOUNT --questions 200 --responses 2
  ./run_experiment.sh --questions 50 --responses 1 --run-name delta_pilot_50

Load your site's Python 3.11/3.12 environment first if needed. Direct inference
must run on a GPU compute node, not a login node. --setup downloads large wheels.
EOF
}

while (($#)); do
  case "$1" in
    --submit) SUBMIT=1; shift ;;
    --run) shift ;; # Internal marker used by the self-submitted job.
    --setup) SETUP=1; shift ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --cpu-offload) CPU_OFFLOAD=1; shift ;;
    --retry-failed) RETRY_FAILED=1; shift ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --time) WALLTIME="$2"; shift 2 ;;
    --questions) QUESTIONS="$2"; shift 2 ;;
    --responses) RESPONSES="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --prompt-variant) PROMPT_VARIANT="$2"; shift 2 ;;
    --manifest) MANIFEST_FILE="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    --max-context-tokens) MAX_CONTEXT_TOKENS="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --max-image-tokens) MAX_IMAGE_TOKENS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
[[ "$QUESTIONS" =~ ^[1-9][0-9]*$ && "$RESPONSES" =~ ^[1-9][0-9]*$ ]] || { echo "Positive question/response counts required" >&2; exit 2; }
[[ "$PRECISION" == bf16 || "$PRECISION" == fp16 ]] || { echo "Precision must be bf16 or fp16" >&2; exit 2; }
[[ "$PROMPT_VARIANT" == base || "$PROMPT_VARIANT" == idis || "$PROMPT_VARIANT" == document_guided ]] || { echo "Invalid prompt variant" >&2; exit 2; }
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ && "$RUN_NAME" != . && "$RUN_NAME" != .. ]] || { echo "Invalid run name" >&2; exit 2; }
[[ "$DATA_ROOT" == /* ]] || DATA_ROOT="$LAUNCH_DIR/$DATA_ROOT"
[[ "$RESULTS_ROOT" == /* ]] || RESULTS_ROOT="$LAUNCH_DIR/$RESULTS_ROOT"
[[ "$VENV_DIR" == /* ]] || VENV_DIR="$LAUNCH_DIR/$VENV_DIR"
if [[ -n "$MANIFEST_FILE" ]]; then
  [[ "$MANIFEST_FILE" == /* ]] || MANIFEST_FILE="$LAUNCH_DIR/$MANIFEST_FILE"
  [[ -f "$MANIFEST_FILE" ]] || { echo "Manifest not found: $MANIFEST_FILE" >&2; exit 2; }
fi
mkdir -p "$RESULTS_ROOT/$RUN_NAME"

if ((SUBMIT)); then
  [[ -n "$ACCOUNT" ]] || { echo "Supply --account or DELTA_ACCOUNT" >&2; exit 2; }
  command -v sbatch >/dev/null || { echo "sbatch is unavailable; submit from Delta" >&2; exit 2; }
  # Remove just --submit, retaining all other arguments verbatim (including spaces).
  FORWARDED=()
  for arg in "${ORIGINAL_ARGS[@]}"; do
    [[ "$arg" == --submit ]] || FORWARDED+=("$arg")
  done
  export TV_REPO_ROOT="$REPO_ROOT"
  export TV_LAUNCH_DIR="$LAUNCH_DIR"
  sbatch --account="$ACCOUNT" --partition="$PARTITION" --time="$WALLTIME" \
    --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=32G --gpus-per-node=1 \
    --job-name="$RUN_NAME" --chdir="$REPO_ROOT" \
    --output="$RESULTS_ROOT/$RUN_NAME/slurm-%j.out" --export=ALL \
    "$REPO_ROOT/run_experiment.sh" --run "${FORWARDED[@]}"
  exit 0
fi

cd "$REPO_ROOT"
export HF_HOME="${HF_HOME:-${SCRATCH:-$REPO_ROOT/.cache}/tunnel-vision/huggingface}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
if ((SETUP)); then
  "$PYTHON_BIN" "$REPO_ROOT/scripts/check_gpu_python.py"
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    "$VENV_DIR/bin/python" "$REPO_ROOT/scripts/check_gpu_python.py"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url "$TORCH_INDEX_URL"
  "$VENV_DIR/bin/python" -m pip install -r requirements.txt
fi
PY="$VENV_DIR/bin/python"
[[ -x "$PY" ]] || { echo "Missing environment: run with --setup first or set --venv" >&2; exit 2; }
"$PY" "$REPO_ROOT/scripts/check_gpu_python.py"
if ((!PREPARE_ONLY)); then
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU: use --submit or a GPU allocation"'
fi
if [[ -z "$MANIFEST_FILE" ]]; then
  "$PY" -m tunnel_vision.prepare --data-root "$DATA_ROOT" --sizes 50 200 "$QUESTIONS" --image-subset-size "$QUESTIONS"
  MANIFEST_FILE="$DATA_ROOT/manifest_$QUESTIONS.jsonl"
else
  echo "Using saved manifest: $MANIFEST_FILE (gold images must already exist under $DATA_ROOT)"
fi
if ((PREPARE_ONLY)); then
  echo "Prepared manifests and gold images. No inference or judging performed."
  exit 0
fi
FLAGS=()
((CPU_OFFLOAD)) && FLAGS+=(--cpu-offload)
((RETRY_FAILED)) && FLAGS+=(--retry-failed)
set +e
"$PY" -m tunnel_vision.infer --manifest "$MANIFEST_FILE" \
  --data-root "$DATA_ROOT" --output-dir "$RESULTS_ROOT/$RUN_NAME" \
  --responses "$RESPONSES" --precision "$PRECISION" --prompt-variant "$PROMPT_VARIANT" \
  --max-context-tokens "$MAX_CONTEXT_TOKENS" --max-new-tokens "$MAX_NEW_TOKENS" \
  --max-image-tokens "$MAX_IMAGE_TOKENS" "${FLAGS[@]}" "${EXTRA[@]}"
INFERENCE_STATUS=$?
set -e
if [[ -f "$RESULTS_ROOT/$RUN_NAME/run.json" ]]; then
  "$PY" -m tunnel_vision.summarize --run-dir "$RESULTS_ROOT/$RUN_NAME"
fi
echo "Results: $RESULTS_ROOT/$RUN_NAME. Copy this directory locally to invoke judging separately."
exit "$INFERENCE_STATUS"
