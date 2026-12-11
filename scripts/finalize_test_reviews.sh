#!/usr/bin/env bash
# Apply downloaded reviews, reuse exact decisions, and refresh all three test reports.
set -euo pipefail
review_dir="${1:-$HOME/Downloads}"
review_dir="$(cd "$review_dir" && pwd)"
cd "$(dirname "$0")/.."

# Apply every export before searching across runs for reusable human decisions.
for model_run in base8b_v1 clean8b_v1 distractor8b_v1; do
  run_dir="downloads/test32/$model_run/test_q32_r1_t8192"
  review_file="$review_dir/human_review_${model_run}_test_q32_r1_t8192.jsonl"
  if [ -f "$review_file" ]; then
    python3 -m tunnel_vision.adjudicate --run-dir "$run_dir" --audit-file "$review_file"
  fi
done

for model_run in base8b_v1 clean8b_v1 distractor8b_v1; do
  run_dir="downloads/test32/$model_run/test_q32_r1_t8192"
  case "$model_run" in
    base8b_v1) model_label="Frozen base" ;;
    clean8b_v1) model_label="Clean SFT" ;;
    distractor8b_v1) model_label="Distractor SFT" ;;
  esac
  python3 -m tunnel_vision.review --run-dir "$run_dir" --data-root data/unidoc_source --history-root downloads
  python3 -m tunnel_vision.summarize --run-dir "$run_dir"
  python3 midreport/clean8b_v1/generate.py --run-dir "$run_dir" \
    --out-dir "midreport/test32/$model_run" --label "$model_label"
done

python3 midreport/test32/compare.py
python3 midreport/test32/sft_analysis.py
python3 midreport/test32/page_order.py
