# Training from a fresh fork

This guide takes a fresh checkout through dataset creation, clean/distractor SFT,
and DPO. Run commands in **Bash from the repository root**. Setup and dataset
preparation need network access; model inference and training need **one allocated
NVIDIA GPU**. These commands never invoke an LLM judge automatically.

## Colab SFT

Use [train_in_colab.ipynb](train_in_colab.ipynb) instead of the shell setup below:

1. Build `output/tunnel-vision-code.zip` with `python3 scripts/package_code.py`.
2. Open the notebook in Colab, select a GPU runtime, and run the Drive mount cell.
3. Set `MODEL_ID` and `SFT_VARIANT` (`clean` or `distractor`); leave `RUN_MODE='smoke'`
   initially. Upload the code ZIP when prompted, then run the remaining cells.
4. After the smoke run succeeds, set `RUN_MODE='full'` and rerun from configuration.
   It uses a separate output directory. Keep settings equal across SFT conditions.

The notebook installs Python 3.11 and the pinned training dependencies, downloads
the dataset to Drive, and stages selected images locally. No dataset ZIP is
needed. An A100-class GPU is preferable for unquantized 8B training; configure the
2B model for a smaller GPU and check memory with the smoke run. No quantization
or CPU offload is used. Precision is selected from GPU capabilities; context is
16,384 tokens by default. The notebook checkpoints every 25 optimizer steps in
full mode, including validation, rather than the CLI's default 100 steps.

Outputs live under `MyDrive/TunnelVision/training/<run_name>_<mode>/`, input
snapshots under `sft_inputs/`, and terminal logs under `logs/`. Keep Drive quota
available for optimizer checkpoints. After a disconnect, rerun setup with the
same source/settings and set `RESUME_CHECKPOINT` to a finished checkpoint folder.
Work after that checkpoint may be lost. Environments and model weights are local
and must be restored after runtime resets. No DPO or judging runs automatically.

For **noisy SFT in Colab**, set `SFT_VARIANT='distractor'`, first with
`RUN_MODE='smoke'`, then `'full'`. Keep `RESUME_CHECKPOINT=None` for a new run.
The default run name changes with the variant, so clean/noisy adapters stay
separate. Reuse the same dataset; keep all other experimental settings matched.

For Modal instead, see [MODAL.md](MODAL.md): the launcher sends local code,
downloads data remotely, runs SFT followed by inference, and saves downloadable
adapters, checkpoints and results in a persistent Modal Volume.
The [noisy SFT walkthrough](MODAL.md#noisy-distractor-aware-sft) includes its smoke,
training, resume, inference, and download commands.

## 1. Clone and install

Replace `YOUR_GITHUB_USERNAME` with the owner of your fork, which must contain the
updated training code:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/Tunnel-Vision.git
cd Tunnel-Vision
```

Use Python **3.11 or 3.12**. On Delta, load the module that previously supplied
Python 3.12; check its version before creating the environment:

```bash
module load miniforge3-python  # Delta only; omit on other machines
python3 --version
python3 scripts/check_gpu_python.py

export VENV_DIR="$PWD/.venv-training"
python3 -m venv "$VENV_DIR"
export TV_PYTHON="$VENV_DIR/bin/python"
"$TV_PYTHON" -m pip install --upgrade pip
"$TV_PYTHON" -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$TV_PYTHON" -m pip install -r requirements-training.txt
```

If the module name is unavailable, use `module spider miniforge3-python` to find
its current name/prerequisites. A Python 3.9 environment must be replaced, not
reused. The CUDA wheels require a compatible NVIDIA driver.

## 2. Set paths and the model

Run this block again in each new shell, after returning to the repository root.
Scratch is used when `$SCRATCH` is set; otherwise files go under the ignored
`data/` directory. Copy finished artifacts to persistent storage before scratch
cleanup.

```bash
export VENV_DIR="$PWD/.venv-training"
export TV_PYTHON="$VENV_DIR/bin/python"
export TV_STORAGE="${SCRATCH:-$PWD/data}/tunnel-vision"
export HF_HOME="$TV_STORAGE/huggingface"
export DATA_ROOT="$TV_STORAGE/unidoc_source"
export DATASET="$TV_STORAGE/unidoc_v2"
export MODEL_ID=Qwen/Qwen3-VL-8B-Thinking
export RUNS="$TV_STORAGE/runs/qwen3_vl_8b"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RUNS"
```

For the smaller model, set `MODEL_ID=Qwen/Qwen3-VL-2B-Thinking` and change `RUNS`
to a new directory such as `$TV_STORAGE/runs/qwen3_vl_2b`. Adapters must match
their base model. Both options use unquantized LoRA; GPU fit still needs testing.

To authenticate Hugging Face downloads, set `HF_TOKEN` in the environment. This
optional Bash prompt hides the token:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN
export HF_TOKEN
echo
```

## 3. Create and freeze the dataset

```bash
"$TV_PYTHON" -m dataset_creation.build \
  --data-root "$DATA_ROOT" --output-dir "$DATASET" \
  --train 800 --val 96 --test 128 --seed 42 --download-images

cat "$DATASET/image_verification.json"
```

The builder downloads the pinned UniDoc-Bench QA metadata and every referenced
page image. **No dataset ZIP or manual image upload is needed.** Wait for image
verification to say `complete` before training. The default build references
5,615 distinct images. Downloads are reused after an interruption; rerun the same
command. If metadata is already cached, add `--qa-dir "$DATA_ROOT/data"` to avoid
fetching it again.

The splits keep source PDFs and donor PDFs separate across train/validation/test.
Clean inputs contain only gold pages; noisy inputs add random or nearby original
pages. The gold block can appear first, in the middle, or last.

| File | Rows | Purpose |
|---|---:|---|
| `train_clean_sft.jsonl` | 3,200 | 800 questions, each clean context repeated four times |
| `train_distractor_sft.jsonl` | 3,200 | Same questions: clean plus 1, 2, and 4 distractors |
| `val_select.jsonl` | 288 | Shared validation panel for checkpoint selection |
| `val.jsonl` | 864 | Full validation panel: 96 questions × 9 variants |
| `test.jsonl` | 1,152 | Held-out evaluation: 128 questions × 9 variants |
| `train_dpo_contexts.jsonl` | 2,400 | Noisy training inputs for preference collection |
| `val_dpo_contexts.jsonl` | 768 | Noisy validation inputs for preference collection |

Keep the generated manifests and `dataset.json` fixed across models. The builder
also reserves previous evaluation documents; extra local result manifests can
change that reservation. Teammates should compare `dataset.json` fingerprints or
share the same frozen manifests. A changed configuration or older builder output
requires a new `--output-dir`; update `DATASET` accordingly.

Targets contain the original answer and gold page citations. They do not contain
verified reasoning traces. See [dataset construction](dataset_creation/README.md)
for the selection rules and row fields.

## 4. Check the inputs, then smoke-test on a GPU

The preflight needs no GPU and loads no model weights:

```bash
"$TV_PYTHON" -m tunnel_vision.train --dry-run \
  --train-file "$DATASET/train_distractor_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/preflight"
```

Make a tiny smoke dataset containing the two longest training and validation
contexts, retaining the original split separation:

```bash
"$TV_PYTHON" - <<'PY'
import os
from pathlib import Path
from tunnel_vision.common import read_jsonl, write_jsonl

dataset, output = Path(os.environ["DATASET"]), Path(os.environ["RUNS"])
for split, filename in (("train", "train_distractor_sft.jsonl"), ("val", "val_select.jsonl")):
    rows = read_jsonl(dataset / filename)
    rows.sort(key=lambda row: len(row["context_image_paths"]), reverse=True)
    write_jsonl(output / f"smoke_{split}.jsonl", rows[:2])
PY
```

Inside an allocated GPU node, check CUDA and run two optimizer steps:

```bash
nvidia-smi
"$TV_PYTHON" -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'

"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$RUNS/smoke_train.jsonl" \
  --eval-file "$RUNS/smoke_val.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/smoke_sft" \
  --max-steps 2 --gradient-accumulation-steps 1 --eval-steps 1
```

Weights download on first use. This tests the largest page counts; actual token
lengths and GPU memory can still vary with page content. If needed, choose the
2B model or reduce `--max-image-tokens` from 1,024 to 512/256. Apply the same chosen
image budget to every training and evaluation command, including DPO reference
scoring. Inputs exceeding `--max-context-tokens` fail rather than dropping pages.
FP16 is available via `--precision fp16` when BF16 is unsupported. An unquantized
8B training run is not guaranteed to fit a Colab T4.

## 5. Train the two SFT baselines

Run on an allocated GPU, using separate output directories:

```bash
# Clean SFT.
"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$DATASET/train_clean_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/sft_clean"

# Noisy (distractor-aware) SFT, starting independently from the same base model.
"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$DATASET/train_distractor_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/sft_distractor"
```

Defaults: BF16, rank-16 language-model LoRA, learning rate `2e-5`, one epoch,
microbatch one, accumulation eight, 32,768 context tokens, and 1,024 image
tokens/page. The base model and vision encoder stay frozen. Keep settings equal
between SFT conditions; the clean file already includes its four repetitions.

Training supervises answer/citation completions. For these targets, the thinking
block is closed in the unsupervised input prefix; inference retains the native
Thinking prompt. Measure reasoning behavior rather than assuming it is preserved.

Validation uses teacher-forced loss. The best saved adapter is written at the run
root; `completed.json` records its checkpoint and metrics. By default, evaluation
and checkpoints occur every 100 optimizer steps, with two checkpoints retained.

### Submitting on Delta

After setup, dataset creation, and a successful smoke run, the following submits
clean SFT using the exported variables above:

```bash
sbatch --account=YOUR_DELTA_ALLOCATION --partition=gpuA100x4 \
  --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=4 --mem=48G \
  --time=12:00:00 --export=ALL --chdir="$PWD" \
  --job-name=sft_clean --output="$RUNS/sft_clean-%j.out" \
  --wrap='"$TV_PYTHON" -m tunnel_vision.train --train-file "$DATASET/train_clean_sft.jsonl" --eval-file "$DATASET/val_select.jsonl" --data-root "$DATA_ROOT" --output-dir "$RUNS/sft_clean"'
```

For noisy SFT, submit the prepared distractor file to a separate run:

```bash
sbatch --account=YOUR_DELTA_ALLOCATION --partition=gpuA100x4 \
  --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=4 --mem=48G \
  --time=12:00:00 --export=ALL --chdir="$PWD" \
  --job-name=sft_distractor --output="$RUNS/sft_distractor-%j.out" \
  --wrap='"$TV_PYTHON" -m tunnel_vision.train --train-file "$DATASET/train_distractor_sft.jsonl" --eval-file "$DATASET/val_select.jsonl" --data-root "$DATA_ROOT" --output-dir "$RUNS/sft_distractor"'
```

Replace the allocation and adjust walltime using measured throughput. Twelve
hours is an example request, not a runtime estimate. Use the same submission
pattern for the DPO command below. `run_experiment.sh` launches
inference; training uses `python -m tunnel_vision.train` directly.

To resume, rerun the **original training command with the same settings** and add
`--resume "$RUNS/sft_distractor/checkpoint-100"`, replacing the path with an
existing checkpoint in that run. Keep the original code checkout too: source and
input hashes are checked. There is no emergency checkpoint at walltime expiry.

## 6. Collect and review DPO preferences

The dataset builder creates DPO **inputs**, not chosen/rejected pairs. First
finish distractor SFT. As a starting collection budget, select one noisy context
per question for 400 training questions and all 96 validation questions:

```bash
"$TV_PYTHON" - <<'PY'
import os
import random
from pathlib import Path
from tunnel_vision.common import read_jsonl, write_jsonl

dataset, output = Path(os.environ["DATASET"]), Path(os.environ["RUNS"]) / "dpo_inputs"
for split, count in (("train", 400), ("val", 96)):
    rows = read_jsonl(dataset / f"{split}_dpo_contexts.jsonl")
    random.Random(42).shuffle(rows)
    selected = {}
    for row in rows:
        selected.setdefault(row["question_id"], row)
        if len(selected) == count:
            break
    write_jsonl(output / f"{split}.jsonl", selected.values())
PY
```

On a GPU, sample two actual SFT responses per selected input:

```bash
for split in train val; do
  "$TV_PYTHON" -m tunnel_vision.infer \
    --manifest "$RUNS/dpo_inputs/$split.jsonl" --data-root "$DATA_ROOT" \
    --adapter "$RUNS/sft_distractor" \
    --output-dir "$RUNS/dpo_candidates_$split" --responses 2
done
```

Inspect each run's `predictions.jsonl` and `manifest.jsonl` locally, together with
the source page images. Copy those files and the relevant images from Delta if
reviewing on another machine. Optional Codex judging is a separate local step;
see [local judging](README.md#local-judging-with-your-codex-subscription). Judge scores alone do not constitute
an approved preference pair.

For each usable question, choose a supported response and an actual worse model
response under the **same context**. Skip ties, ambiguous cases, malformed
responses, and cases with no supported candidate. Collect more candidates if
needed; 400 questions do not guarantee 400 usable pairs. Aim for roughly 300–500
approved training pairs, with separate validation pairs. Never use test questions.

Create one review JSONL file containing records for both splits. This Python
example creates an unapproved template for one selected question:

```bash
"$TV_PYTHON" - <<'PY'
import os
from pathlib import Path
from tunnel_vision.common import digest, read_jsonl, write_jsonl

root = Path(os.environ["RUNS"])
row = read_jsonl(root / "dpo_inputs/train.jsonl")[0]
write_jsonl(root / "reviewed_pairs.jsonl", [{
    "example_id": row["example_id"], "context_hash": digest(row),
    "chosen": "", "rejected": "", "reason": "", "approved": False,
}])
PY
```

Run the template example once, then edit/append records; rerunning it replaces
that review file. Fill `chosen` and `rejected` with the selected response strings,
write the human verification reason, and set `approved` to `true` after review.
Use the exact selected row to compute each `context_hash`. Include at most one
approved pair per question and include validation records from `dpo_inputs/val.jsonl`.

Both responses require `<answer>…</answer><evidence>["page ID", …]</evidence>`.
The chosen response must cite exactly the gold page IDs. Prefer final-answer-only
pairs for the current answer-stage training: retain the selected answer and
citations from each real response. If retaining reasoning, both responses must
contain their reasoning and `</think>`. Do not mix formats within a pair or use
the raw output's end-of-turn control tokens as answer text.

## 7. Export preferences and train DPO

Put the reviewed file on the training machine at `$RUNS/reviewed_pairs.jsonl`, then:

```bash
export DPO_DATASET="$TV_STORAGE/unidoc_v2_dpo"
"$TV_PYTHON" -m dataset_creation.export_dpo \
  --dataset-dir "$DATASET" --reviews "$RUNS/reviewed_pairs.jsonl" \
  --output-dir "$DPO_DATASET"

"$TV_PYTHON" -m tunnel_vision.train --mode dpo --dry-run \
  --adapter "$RUNS/sft_distractor" \
  --train-file "$DPO_DATASET/train.jsonl" --eval-file "$DPO_DATASET/val.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/dpo"

# Allocated GPU required from here.
"$TV_PYTHON" -m tunnel_vision.train --mode dpo \
  --adapter "$RUNS/sft_distractor" \
  --train-file "$DPO_DATASET/train.jsonl" --eval-file "$DPO_DATASET/val.jsonl" \
  --data-root "$DATA_ROOT" --output-dir "$RUNS/dpo" \
  --learning-rate 5e-6 --beta 0.1 --eval-steps 10
```

Both exported splits must be nonempty. The exporter validates context hashes,
formats, gold citations, split membership, and human approval; semantic validity
still depends on review. Changed preferences require a new export directory.
The shorter evaluation interval suits this smaller preference dataset; keep the
same interval when resuming DPO. Smoke-test DPO first with a **different** output
directory and `--max-steps 2 --gradient-accumulation-steps 1 --eval-steps 1`.

DPO first caches reference log probabilities from the starting SFT adapter in
`reference_logps.jsonl`, then optimizes against that fixed reference. It loads
one base model with LoRA, rather than a second 8B reference model.

## 8. Evaluate the saved adapters

```bash
"$TV_PYTHON" -m tunnel_vision.infer \
  --manifest "$DATASET/val.jsonl" --data-root "$DATA_ROOT" \
  --adapter "$RUNS/dpo" --output-dir "$RUNS/dpo_val" --responses 1
```

Change the adapter/output directory for clean SFT and distractor SFT. Omit
`--adapter` for the frozen model. Use identical prompts, decoding settings, image
budgets, and response counts across comparisons. Freeze model choices using
validation before evaluating `test.jsonl`. Copy inference results locally for
explicit judging; training validation loss is not answer correctness.

For implementation details and metric definitions, see
[the shared training guide](training/README.md).
