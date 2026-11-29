# Tunnel Vision: Making Multimodal LLMs Ignore Distractions
## Ritvik Sood (ritvikso), Shrikara Arun (shrikara) and Rayna Bhattacharyya (raynab)

Clean UniDoc-Bench midpoint baseline. Original questions and **all annotated gold
page images** are supplied to frozen Qwen3-VL-8B-Thinking. No added distractors,
retriever or training is used. The default baseline does not use the Idis
attribute-guiding prompt; guided variants are explicitly selected below.

## Default experiments

| Profile | Questions | Responses/question | Weights | Context ceiling | Placement |
| --- | ---: | ---: | --- | ---: | --- |
| Colab T4 | 50 | 1 | **Unquantized FP16** | **16,384** | GPU + explicit CPU layer offload |
| Delta A100 40 GB | 200 | 2 | Unquantized BF16 | 32,768 | One GPU |

Both use temperature 0.7, top-p 0.95, no top-k filtering, 8,192 maximum new
tokens, and at most approximately 1,024 visual tokens per page. Original image
files are unchanged; the model processor resizes once, preserving aspect ratio.
The context ceiling includes visual input and generated output. A response
reaching the output ceiling is marked truncated, not silently discarded.

**T4 memory:** halving context does not halve model weight storage. The full
checkpoint needs roughly 16-18 GB for weights alone, before vision activations
and KV cache. The notebook therefore keeps FP16 weights, uses the requested
16,384 context limit, and enables CPU offload with a 10 GiB GPU weight budget.
CPU/disk offload may be very slow. The earlier 4-bit timing estimate does not
apply to this configuration. The notebook exposes the offload switch and memory
budgets; do not assume an 8B model fits GPU-only on T4.

## Colab

1. Open [run_in_colab.ipynb](run_in_colab.ipynb) in Colab and select a T4 GPU runtime.
2. Run all cells. **The first code cell connects to Google Drive.**
3. When prompted, upload `output/tunnel-vision-code.zip`. To rebuild the archive
   after editing code, run `python3 scripts/package_code.py` locally.
4. The notebook creates an isolated Python environment, prepares the fixed subset,
   downloads its gold images, and starts inference. No API keys are required.

By default, persistent files are under `MyDrive/TunnelVision/`:

```text
code/                       uploaded source for subsequent sessions
data/unidoc/                manifests, selection metadata, gold page images
results/colab_t4_50_r1_fp16_ctx16k/
colab_t4_50_r1_fp16_ctx16k_results.zip
```

The notebook uses Colab `!` terminal commands and installs `uv` from PyPI to
provision Python 3.11 independently of the
Colab kernel. It supports Python 3.13 kernels even when the system Python lacks
`ensurepip`/`python3-venv`. It does not download the `astral.sh` installer.
Terminal output appears directly in the cells, and failed commands stop setup.
It reuses a compatible environment on repeat runs.

The model cache, execution source, environment, and disk-offload folder use
Colab's local storage. They can be recreated after a disconnect. Responses are
flushed and synced to Drive individually. Re-run with the same settings/name to
skip completed responses. Set `RETRY_FAILED=True` to retry recorded failures.
Changing any inference setting or source implementation requires a new run name.

Instead of ZIP upload, set `SOURCE_MODE='drive'` after copying this code into
`CODE_DIR`. Git mode is available **after these changes are pushed**; the existing
remote branch does not automatically contain local edits.

## Delta

Copy this repository to Delta. Load your site's Python 3.11/3.12 environment
first if needed. Set `DATA_ROOT` and `HF_HOME` to scratch for large downloads.
On the newer Cray/RHEL9 environment, GCC is supplied by `gcc-native` and is
normally already loaded; the older `module load gcc python` instruction does
not apply. Use `module spider miniforge3-python` to discover the Python module.
The default CUDA wheels target CUDA 12.8 and require a compatible NVIDIA driver.
The setup command installs its own isolated environment and does not require
vLLM, FlashAttention, or API keys.

Prepare the environment and data on a node with network access:

```bash
./run_experiment.sh --setup --prepare-only
```

Submit the default 200-question, two-response BF16 job:

```bash
./run_experiment.sh --submit --account YOUR_DELTA_ACCOUNT \
  --questions 200 --responses 2 --precision bf16 \
  --run-name delta_a100_200_r2_bf16 --time 12:00:00
```

If you skipped the preparation step, add `--setup` to the submission; installation
and downloads will then consume allocation time. To use another partition:

```bash
./run_experiment.sh --submit --account YOUR_DELTA_ACCOUNT \
  --partition gpuA40x4 --run-name delta_a40_200_r2_bf16
```

Inside an existing **GPU allocation**, run the same script without `--submit`:

```bash
./run_experiment.sh --questions 50 --responses 1 --run-name delta_a100_pilot_50
```

`./run_experiment.sh --help` lists parameters. Defaults can also be set with
`NUM_QUESTIONS`, `NUM_RESPONSES`, `PRECISION`, `PROMPT_VARIANT`, `RUN_NAME`, `DATA_ROOT`,
`RESULTS_ROOT`, `VENV_DIR`, `DELTA_ACCOUNT`, `DELTA_PARTITION`, `WALLTIME`,
`MAX_CONTEXT_TOKENS`, `MAX_NEW_TOKENS`, and `MAX_IMAGE_TOKENS`.
Additional inference options follow `--`, for example `-- --response-seed 2001`.
Use absolute paths for data, environment and result directories when submitting.

The default environment is `.venv-gpu`. `PYTHON_BIN` chooses the Python used to
create it; `TORCH_INDEX_URL` selects the wheel index. GPU inference on a login
node is rejected. A nonzero exit after inference means failures were recorded;
already completed responses remain available and are not overwritten.

If pip lists only PyTorch 2.7/2.8 while trying to install 2.10, check the **venv's**
Python version. Python 3.9 is unsupported by the pinned stack. Load a supported
interpreter and create a fresh environment; loading a module does not upgrade
an existing Python 3.9 venv:

```bash
module spider miniforge3-python
module load miniforge3-python
conda create --prefix "$PWD/.python311" --override-channels -c conda-forge python=3.11 pip -y
export PYTHON_BIN="$PWD/.python311/bin/python"
export VENV_DIR="$PWD/.venv-gpu-py311"
"$PYTHON_BIN" --version
./run_experiment.sh --setup --prepare-only --questions 64 --responses 1
```

If `module spider` lists prerequisites or a versioned name, follow that output
when loading the module. It is authoritative for your login node. The private
Conda prefix supplies Python only; GPU packages remain in the isolated venv.
No `conda init`, compiler swap, or module purge is needed for these commands.

Keep `VENV_DIR` exported when submitting. The launcher checks both the setup
interpreter and existing environment before installing or running GPU packages.

**Neither launcher invokes judging.** The final summary command calculates
only local metrics; semantic scores stay empty until local judging is performed.

### Running the Idis prompt comparison

Select `--prompt-variant idis` to add the exact two sentences:
"First identify the main object. Base your reasoning only on that object's own visual attributes."
The document-QA question, page inputs, and answer/evidence format stay the same.
This transfers the quoted guidance, not the original nine-class classification task.

Reuse the baseline run's saved manifest and cached images, with a new run name:

```bash
./run_experiment.sh --submit --account "$DELTA_ACCOUNT" \
  --venv "$VENV_DIR" --data-root "$DATA_ROOT" \
  --manifest "$PWD/results/BASELINE_RUN/manifest.jsonl" \
  --responses 1 --precision bf16 --prompt-variant idis \
  --run-name delta_a100_idis_r1 --time 02:00:00
```

Replace `BASELINE_RUN` with the actual folder name. Match the baseline's response
count, precision, decoding settings, token limits, and seeds. `--manifest` overrides
`--questions` and skips dataset preparation; the referenced images must already
exist under `--data-root`. Inside an existing GPU allocation, omit `--submit`.
The new run's `run.json` records the prompt variant, template, and hash.

For a document-specific adaptation, use `--prompt-variant document_guided` and
another new run name. It directs reasoning to relevant text, tables, and figures
instead of an object's visual attributes. Label it as adapted guidance, not the
verbatim Idis prompt. `--prompt-variant base` is the original unguided baseline.

These code changes affect the implementation hash: retain the original code copy
if resuming an older baseline. Existing outputs remain usable for local judging.
For runs stopped by walltime, compare matching completed question/response IDs
and report the actual sample count. Judge each run locally with the same rubric.

## Local judging with your Codex subscription

Copy/download each **entire run directory** from Drive/Delta into local `results/`.
The run directory already contains the questions and references; no GPU libraries,
weights, original PDF files, or page images are needed for reference-based judging.
Python 3.11+ and the signed-in Codex CLI are sufficient.

```bash
codex login status
python3 -m tunnel_vision.judge --run-dir results/delta_a100_200_r2_bf16 --dry-run
```

The dry run writes a prompt preview and makes **no model calls**. Choose the exact
judge model available in your Codex account (use the CLI model picker to check):

```bash
python3 -m tunnel_vision.judge \
  --run-dir results/delta_a100_200_r2_bf16 \
  --backend codex --judge-model YOUR_CODEX_MODEL --batch-size 5
python3 -m tunnel_vision.summarize --run-dir results/delta_a100_200_r2_bf16
```

Use the same judge model for the T4 run. The default shared reference-claim cache
is `results/reference_claims.jsonl`; `--claims-cache` can choose another location.
Claims are extracted once per question/reference/judge/rubric. Each final answer is
graded independently against that fixed checklist. Model reasoning and experiment
identities are withheld. Codex is invoked in a fresh temporary directory with a
read-only sandbox, an explicit model, a JSON schema, and no user configuration.
Your saved login is reused. These calls consume your Codex usage allowance.

Judgments checkpoint after each validated batch. `--limit 30` limits new response
judgments; rerunning continues unfinished work. Invalid JSON, changed identifiers,
incorrect coverage lengths, or inconsistent verdicts trigger bounded retries,
then an error. They are never silently converted into incorrect model answers.

For an independent Gemini check, install only the optional judge dependency and
set `GEMINI_API_KEY` in your local environment. Do not put it in notebook cells or
commit it. Choose a currently available free-tier model from your AI Studio project:

```bash
python3 -m pip install -r requirements-judge.txt
python3 -m tunnel_vision.judge \
  --run-dir results/delta_a100_200_r2_bf16 --backend gemini \
  --judge-model YOUR_GEMINI_MODEL --judgment-name gemini --limit 30 --request-delay 5
```

The named comparison writes `judgments.gemini.jsonl` and never replaces the primary
Codex judgments. Quotas depend on your Gemini project; reduce request rate or resume
later if needed. Changing the primary judge/rubric within an existing run is rejected.

### Human audit

`audit_sample.jsonl` contains up to 30 reproducibly sampled judgments with blank
`human_correct`, `human_coverage`, and `human_notes` fields. Inspect the reference,
candidate and, where necessary, original pages. Fill a boolean correctness label
and one boolean per required claim for each audited case. Apply explicit human labels:

```bash
python3 -m tunnel_vision.adjudicate --run-dir results/delta_a100_200_r2_bf16 \
  --audit-file results/delta_a100_200_r2_bf16/audit_sample.jsonl
python3 -m tunnel_vision.summarize --run-dir results/delta_a100_200_r2_bf16
```

Human decisions are saved separately and take precedence in summary scores. Raw
LLM judgments remain intact. Cases marked `needs_review` remain unscored until
adjudicated; all of them are exported in `review_queue.jsonl` with the same editable
human fields. Apply that file with the same adjudication command if needed.
Report how many cases were human-adjudicated and judge/human agreement.

## Metrics and output files

| File | Contents |
| --- | --- |
| `run.json` / `manifest.jsonl` | Immutable configuration and exact selected questions |
| `predictions.jsonl` | Raw output, token IDs/counts, answer, citations, seed, timing, finish/error status |
| `attempts.jsonl` | GPU/environment/package metadata, device map, active time for completed attempts |
| `judgments.jsonl` | Separately generated primary judge results with prediction/prompt hashes |
| `human_judgments.jsonl` | Explicit human overrides, when provided |
| `summary.json` | Overall scores, confidence intervals, timing and failure/coverage counts |
| `breakdowns.csv` | Scores by domain, answer modality, question type and gold-page count |
| `response_metrics.jsonl` / `question_metrics.jsonl` | Response-level and question-level measurements |

- **Correctness:** binary semantic correctness, all essential claims covered and no material errors.
- **Completeness:** covered reference claims / required reference claims.
- **Reasoning length:** actual generated token IDs before `</think>`, excluding an
  opening delimiter if generated. Missing boundaries are reported, not guessed.
  Total output and final-segment counts are also saved. EOS is excluded.
- **Evidence accuracy:** exact set match against gold page IDs, plus set precision,
  recall and F1. Unknown IDs reduce precision. All supplied pages are gold, so these
  scores alone provide limited evidence of grounding.
- Repeated responses are averaged **within question**, then across questions.
  Correctness/completeness CIs resample source documents (1,000 bootstrap draws).
- Inference failures/missing final answers score zero; unattempted responses,
  unavailable judgments, and unresolved review cases remain pending. Primary
  semantic metrics stay null until the full run is scored. Partial means are
  explicitly labeled and include their scored-question counts.
- Judging is reference-based; it does **not** measure source-page faithfulness.
  Judge and API failures are distinct from inference/model-answer failures.
- Recorded active GPU time includes loading and CPU-offload waiting. A killed
  process may lack its final attempt record; Slurm/Colab walltime remains the source
  of truth for allocation accounting. Failed retries also consume compute.

## Reproducibility and upstream source

The data release is pinned to `Salesforce/UniDoc-Bench` revision
`2e22c592438d1e52c39bd769aab2901d596af746` (1,600 QA rows across eight domain splits).
The model is pinned to revision `92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b`.
The 200-question subset has 25 questions/domain and 50/modality. A deterministic
round-robin selection makes smaller manifests nested prefixes. All source documents
in the 200-question master selection are listed in `held_out_documents.json` and
must be excluded from future training/development. Sampling is never based on outputs.

Unmodified upstream reference snapshots are in `third_party/`; provenance and
licenses are recorded in [third_party/SOURCES.json](third_party/SOURCES.json).
Upstream scripts are not executed by this pipeline. In particular, the original
UniDoc correctness script contains syntax errors; our implementation does not import it.
Dataset/model use remains governed by their upstream licenses and notices.

## Local verification

```bash
python3 -m pip install pytest nbformat
python3 -m pytest tests -q
bash -n run_experiment.sh
```

Tests exercise nested sampling, page preservation, parsing/token accounting,
interrupted writes, resume guards, GPU-loop behavior with a fake model, judge
validation/resume with a fake provider, and notebook separation from judging.
Actual T4/A100 memory use and throughput must be verified on the target machines.

Sources: [Idis](https://github.com/effl-lab/Idis),
[UniDoc-Bench](https://huggingface.co/datasets/Salesforce/UniDoc-Bench),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
[Delta job guide](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html),
[Codex scripted execution](https://learn.chatgpt.com/docs/non-interactive-mode).

## Shared clean/noisy inference and LoRA training

Start with [TRAINING.md](TRAINING.md) for the fresh-fork setup, dataset download,
SFT runs, and DPO preference collection and training.

See [training/README.md](training/README.md) for configurable Qwen3-VL 8B/2B
inference, clean/distractor-aware SFT, and SFT-initialized DPO. Shared inputs load
all context pages and preserve per-variant IDs. Training/judging are separate.
Install [requirements-training.txt](requirements-training.txt) for LoRA support.
