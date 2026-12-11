# Tunnel Vision: Making Multimodal LLMs Ignore Distractions

Ritvik Sood (`ritvikso`), Shrikara Arun (`shrikara`), and Rayna Bhattacharyya (`raynab`)

We study whether distractor-aware supervised fine-tuning (SFT) helps a vision-language
model answer document questions while ignoring irrelevant pages. This guide runs
UniDoc-Bench experiments on **Modal** and performs judging, human review, and plotting
locally. It covers the frozen base model, clean SFT, and distractor SFT.

## 1. Set up your local checkout

Use Python 3.11 or 3.12 and run the commands below in **Bash from the repository
root**. Local setup needs no CUDA, PyTorch, or GPU; Modal installs the GPU stack
from `requirements-training.txt` remotely.

```bash
git clone --branch training https://github.com/sudokara/Tunnel-Vision.git
cd Tunnel-Vision
python3 -m venv .venv-modal
source .venv-modal/bin/activate
python -m pip install --upgrade pip
python -m pip install modal -r midreport/requirements-report.txt Pillow
python -m modal setup
modal token info
```

Select the Modal workspace that will own the runs and storage. Keep using that
workspace for dataset preparation, training, inference, and downloads. The client
uploads the current local source; you do not need to upload a ZIP or push each
edit to GitHub before launching a job.

Set a Hugging Face token for authenticated dataset and model downloads:

```bash
read -r -s -p 'Hugging Face token: ' HF_TOKEN
export HF_TOKEN
printf '\n'
export TV_MODAL_GPU=A100-80GB
```

The launcher injects `HF_TOKEN` through a Modal Secret. The default model is
`Qwen/Qwen3-VL-8B-Thinking`, with one A100 80 GB GPU, BF16 weights, and no
quantization or CPU offload. To use another supported Qwen3-VL checkpoint, pass
`--model MODEL_ID` consistently to smoke, training, and inference commands.

## 2. Download and freeze the dataset once

```bash
modal run --detach run_on_modal.py --stage prepare
```

Wait for this CPU-only job to finish before starting GPU jobs. Follow the app
URL printed by Modal, or use `modal app list` to find it. Check preparation with:

```bash
modal volume get tunnel-vision-experiments /data/unidoc_v2/image_verification.json -
```

The status must be `complete`. Preparation downloads the pinned
`Salesforce/UniDoc-Bench` release, constructs document-disjoint splits, downloads
all referenced original page images, and verifies them. The default split sizes
are **800 training, 96 validation, and 128 test questions**. Existing downloads
are reused; training and inference do not rebuild the dataset.

| Prepared file | Rows | Purpose |
| --- | ---: | --- |
| `train_clean_sft.jsonl` | 3,200 | Each training question with gold pages only, repeated four times |
| `train_distractor_sft.jsonl` | 3,200 | Each question once clean and once with 1, 2, and 4 added pages |
| `val_select.jsonl` | 288 | Three contexts per validation question for checkpoint selection and validation inference |
| `test.jsonl` | 1,152 | Nine contexts per held-out test question |

Distractor training includes **800 clean, 1,200 random, and 1,200 nearby**
contexts. Random pages come from other documents in the same split; nearby
pages are non-gold pages from the source document. Original reference answers
and gold evidence remain the targets. Questions, their variants, and source/donor
documents stay within one split. See [dataset construction](dataset_creation/README.md)
for selection rules, exclusions, and metadata.

Clean and distractor SFT have matched question frequencies, target counts, and
optimizer settings. Their input lengths and GPU runtimes can differ. Freeze the
prepared files across models rather than resampling distractors for each run.

## 3. Smoke-test, then train both SFT models

Run both smoke tests and inspect their logs before launching full training:

```bash
modal run --detach run_on_modal.py --stage smoke \
  --name clean8b_smoke --variant clean

modal run --detach run_on_modal.py --stage smoke \
  --name distractor8b_smoke --variant distractor
```

A smoke run uses two training rows, two optimizer steps, and a 256-token
inference ceiling. Check that it completes, saves adapter/checkpoint files, and
writes predictions. Truncated smoke answers are expected; these are setup checks,
not reported quality results. Use separate names for the full runs:

```bash
modal run --detach run_on_modal.py --stage train \
  --name clean8b_v1 --variant clean --questions 16 --responses 1

modal run --detach run_on_modal.py --stage train \
  --name distractor8b_v1 --variant distractor --questions 16 --responses 1
```

Both variants start independently from the same frozen base model. They can run
in parallel in separate terminals, subject to your workspace's GPU capacity.
The default training configuration is:

| Setting | Value |
| --- | --- |
| Trainable weights | Language-model LoRA; vision backbone frozen |
| LoRA rank / alpha / dropout | 16 / 32 / 0 |
| Epochs / optimizer steps | 1 / 400 for the default 3,200-row dataset |
| Microbatch / gradient accumulation | 1 / 8 |
| Optimizer / learning rate / seed | AdamW / `2e-5` / 42 |
| Precision / context ceiling | BF16 / 32,768 tokens |
| Image budget | Approximately 1,024 visual tokens per page |
| Checkpoint and validation interval | Every 25 optimizer steps |
| Saved final adapter | Best validation-loss checkpoint |

Targets supervise the reference answer and evidence identifiers; they do not
contain verified reasoning traces. The trainer retains up to two checkpoint
directories, including optimizer/scheduler/RNG state for resuming.

**Training automatically runs validation inference afterward.** Here,
`--questions 16 --responses 1` controls only that inference: 16 validation
questions times three contexts gives 48 responses. It does not reduce the
training dataset. Neither training nor inference invokes an LLM judge.

## 4. Evaluate the same test panel on all three models

Wait for both full SFT runs to complete. The commands below evaluate **32
questions, nine contexts per question, one response per context**: 288 generations
per model. They launch three independent detached jobs in parallel.

```bash
mkdir -p output/modal-logs

nohup modal run --detach run_on_modal.py --stage base \
  --name base8b_v1 --eval-split test --questions 32 --responses 1 \
  --max-new-tokens 8192 > output/modal-logs/base_test.log 2>&1 &

nohup modal run --detach run_on_modal.py --stage infer \
  --name clean8b_v1 --eval-split test --questions 32 --responses 1 \
  --max-new-tokens 8192 > output/modal-logs/clean_test.log 2>&1 &

nohup modal run --detach run_on_modal.py --stage infer \
  --name distractor8b_v1 --eval-split test --questions 32 --responses 1 \
  --max-new-tokens 8192 > output/modal-logs/distractor_test.log 2>&1 &
```

`--stage base` uses no adapter. `--stage infer` loads the completed adapter from
`/storage/runs/<name>/train/`; it does not train again. Inference defaults are
BF16, a 32,768-token context ceiling, 1,024 visual tokens per page, sampling at
temperature 0.7 and top-p 0.95, and the base document-QA prompt. The Idis
object-guidance prompt is not added. The 8,192-token output allowance includes
reasoning and the final answer together.

The nine contexts are clean; random 1/2/4 pages with gold first; nearby 2 pages
with gold first; and random/nearby 2 pages with gold middle or last. All gold
pages are retained, with identical distractors across the position variants.
This is a controlled grid, not every possible type/count/position combination.

Inspect `output/modal-logs/` for app links and use the Modal dashboard for remote
progress. Detached jobs survive a client disconnection; `nohup` also protects the
local submission processes. GPU calls have a 24-hour timeout. Resume incomplete
inference with the same command, source, name, and settings; saved responses are
reused. Do not run duplicate workers for the same output directory.

The reporting commands below expect these run names and the 32-question panel.
For a different panel size or different run names, update the paths in
`scripts/finalize_test_reviews.sh` and `midreport/test32/` before plotting.
The frozen panel and detailed generation settings are in [testing/readme.txt](testing/readme.txt).

## 5. Download results, images, and trained adapters

Modal stores artifacts in the persistent **`tunnel-vision-experiments`** Volume,
mounted remotely at `/storage`:

```text
data/unidoc_source/                 Original metadata and images/
data/unidoc_v2/                     Frozen manifests and dataset provenance
huggingface/                       Cached base-model files
runs/<name>/inputs/                Exact training and evaluation inputs
runs/<name>/train/                 Best LoRA adapter, processor, configuration,
                                  completed.json, and checkpoint-*/ directories
runs/<name>/inference/             Predictions, manifests, metadata, summaries
runs/<name>/logs/                  Training and inference logs
```

The Volume survives completed jobs and is billed separately from compute.
Dataset images and cached model weights are reused by later runs in the same
workspace. A new workspace needs its own preparation and trained adapters.

Download each complete test evaluation into the layout used by the analysis:

```bash
for model_run in base8b_v1 clean8b_v1 distractor8b_v1; do
  mkdir -p "downloads/test32/$model_run"
  modal volume get tunnel-vision-experiments \
    "/runs/$model_run/inference/test_q32_r1_t8192" \
    "downloads/test32/$model_run"
done
```

With an existing destination directory, `get` places the downloaded folder inside
it. Each run should now contain, for example:
`downloads/test32/clean8b_v1/test_q32_r1_t8192/predictions.jsonl`.
Downloads do not continuously sync; rerun with `--force` if intentionally replacing
an older local copy, after preserving any local human judgments.

Download images for the offline review pages and manifests for provenance:

```bash
mkdir -p data/unidoc_source
modal volume get tunnel-vision-experiments /data/unidoc_source/images data/unidoc_source
modal volume get tunnel-vision-experiments /data/unidoc_v2 data
```

Check that all three evaluation manifests match the frozen test panel before
judging or comparing them:

```bash
python - <<'PY'
from pathlib import Path
from tunnel_vision.common import read_jsonl
expected = read_jsonl('testing/test_manifest.jsonl')
for model in ('base8b_v1', 'clean8b_v1', 'distractor8b_v1'):
    path = Path('downloads/test32') / model / 'test_q32_r1_t8192/manifest.jsonl'
    if read_jsonl(path) != expected:
        raise SystemExit(f'Test manifest differs: {path}')
print('All three models use the frozen 288-context panel.')
PY
```

To keep the trained adapters and resumable checkpoints locally as well:

```bash
for model_run in clean8b_v1 distractor8b_v1; do
  mkdir -p "downloads/models/$model_run"
  modal volume get tunnel-vision-experiments \
    "/runs/$model_run/train" "downloads/models/$model_run"
done
```

The adapter is under `downloads/models/<name>/train/`. Keep the whole folder;
it contains LoRA weights and processor/configuration files, rather than a merged
copy of the base model. For an interrupted training run, inspect the remote
`train/` directory and rerun the original training command with
`--resume checkpoint-N`, using a finished checkpoint. If training completed and
only inference failed, use `--stage infer` instead.

## 6. Judge locally and review ambiguous answers

Use the machine where the **Codex CLI is installed and signed in**. Judging needs
no local GPU or model weights. It compares each final answer against the original
reference and a shared checklist of required claims; it does not inspect images
or independently verify visual support. Human review displays the source images.

```bash
codex login status
export JUDGE_MODEL='gpt-6.1-sol'
export RUN=downloads/test32/clean8b_v1/test_q32_r1_t8192
python -m tunnel_vision.judge --run-dir "$RUN" --dry-run
```

The dry run writes `$RUN/judge_preview.json` without model calls. Set `JUDGE_MODEL`
to a model available in your account before the first real judge call, then keep
it fixed across models. The supplied reference cache was created with
`gpt-6.1-sol`; a different judge configuration gets its own cached checklists.
Copy the supplied cache once before first judging, and retain it between runs:

```bash
cp testing/reference_claims.jsonl downloads/test32/reference_claims.jsonl

for model_run in base8b_v1 clean8b_v1 distractor8b_v1; do
  python -m tunnel_vision.judge \
    --run-dir "downloads/test32/$model_run/test_q32_r1_t8192" \
    --backend codex --judge-model "$JUDGE_MODEL" \
    --claims-cache downloads/test32/reference_claims.jsonl --batch-size 5
done
```

Judging uses your Codex allowance. It checkpoints validated batches; rerunning
resumes unfinished judgments. Use `--limit 5` for a small initial check. Do not
change the primary judge model/rubric in an existing run.

Build an offline review page for each model:

```bash
for model_run in base8b_v1 clean8b_v1 distractor8b_v1; do
  python -m tunnel_vision.review \
    --run-dir "downloads/test32/$model_run/test_q32_r1_t8192" \
    --data-root data/unidoc_source --history-root downloads
done
```

Open each run's `human_review.html` in a browser. It shows unresolved cases with
the reference, generated answer, claim checklist, and supplied pages. Mark
correctness and claim coverage, then use **Download reviewed JSONL**. Keep the
original export filenames in your browser's downloads folder. Applied earlier
human decisions are reused only for identical answers, checklists, and page sets;
a repeated question alone is insufficient. An empty page means no cases remain
in that review queue. To inspect the judge's audit sample as well, generate a
separate page with `--audit-file "$RUN/audit_sample.jsonl" --output "$RUN/audit_review.html"`.

Browser choices do not change scores until imported. The next step imports the
standard review exports and checks for remaining unresolved cases. If an export
has a suffix such as `(1)`, apply that supplemental file explicitly first:

```bash
python -m tunnel_vision.adjudicate --run-dir "$RUN" \
  --audit-file /path/to/supplemental_review.jsonl
```

Keep the newest decision for any revised judgment; do not replay an older export
that would overwrite it. Machine judgments and human overrides are stored
separately.

## 7. Apply human decisions and create the plots

Once review exports are ready, run:

```bash
bash scripts/finalize_test_reviews.sh "$HOME/Downloads"
```

Replace the argument if your browser saves exports elsewhere. The script imports
reviews, reuses matching prior decisions, recomputes summaries, and generates the
per-model and shared reports. It makes **no model or judge calls**. If semantic
scores remain unresolved, finish those reviews and rerun; shared comparisons
require all three models to have matching manifests and complete scores.

| Output under `midreport/test32/` | Contents |
| --- | --- |
| `model_comparison.png` | Aggregate correctness, completeness, and evidence F1 |
| `performance_by_context.png` | Model performance for each of the nine contexts |
| `<model>/paired_reasoning_length.png` | Reasoning-length distributions across matched contexts |
| `<model>/evidence_selection.png` | Evidence-page selection diagnostics |
| `sft_comparison/sft_effects.png` | Distractor SFT minus clean SFT, including clean-to-noisy degradation |
| `sft_comparison/sft_robustness_ablations.png` | Distractor count, type, and gold-position comparisons |
| `sft_comparison/sft_evidence_behavior.png` | Citation precision/recall and answer-versus-citation failures |
| `sft_comparison/sft_answer_transitions.png` | Correct/incorrect answer transitions after adding distractors |
| `sft_comparison/sft_output_cost.png` | Reasoning length, total output length, and budget exhaustion |
| `page_order/` | Citation and answer sensitivity to rearranging the same pages |
| `main_results.tex`, `condition_results.tex`, `paired_differences.tex` | LaTeX result tables |
| `comparison.json` and analysis JSON files | Numeric results, uncertainty, and provenance |

To regenerate just the shared reports after summaries/reviews are finalized:

```bash
python midreport/test32/compare.py
python midreport/test32/sft_analysis.py
python midreport/test32/page_order.py
```

Correctness is a question-level fully-correct verdict; completeness is the
fraction of required reference claims covered. Evidence precision/recall/F1 are
computed from cited versus annotated page identifiers, without an LLM judge.
For noisy averages, average the eight contexts within each question first, then
average questions. Error bars are 95% source-document bootstrap intervals; the
resamples do not represent repeated inference or independent training runs.

Outputs that exhaust the generation budget without a final answer remain
zero-scored for answer quality; infrastructure errors remain unscored and must
be resolved before a complete comparison. Missing reasoning boundaries exclude
responses only from the matched reasoning-length analysis. Citation agreement
is not proof that an answer is visually supported, and shorter reasoning alone
is not evidence of better reasoning.

See [MODAL.md](MODAL.md) for additional storage, resumption, and launcher details,
and [the test report guide](midreport/test32/README.md) for analysis definitions.
