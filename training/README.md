# Shared inference, SFT and DPO

Run these commands from the repository root on a **single allocated GPU**.
Training is unquantized LoRA, with one example per microbatch and gradient
accumulation. Start with the smoke run to measure actual memory/time on Delta.
No command here invokes a judge automatically.

## Shared code

- `tunnel_vision/runtime.py`: model/processor loading, ordered page inputs, token
  limits, completion masking and log probabilities. Supports dense Qwen3-VL 8B/2B.
- `tunnel_vision/infer.py`: frozen or adapter inference, checkpoints each response.
- `tunnel_vision/train.py`: one training command, `--mode sft` or `--mode dpo`;
  Hugging Face Trainer handles optimization/checkpoints, PEFT supplies LoRA.
- `tunnel_vision/judge.py`, `adjudicate.py`, `summarize.py`: local-only judging,
  human overrides, and condition-level metrics. Shared reference checklists are
  keyed by question; predictions/judgments are keyed by example and sample.

The vision encoder and base language model are frozen. Rank-16 LoRA targets the
language model's attention and MLP projections, with alpha=32 and dropout=0.
Defaults are BF16, 32,768 context tokens, 1,024 image tokens/page, gradient
checkpointing, accumulation=8, learning rate=2e-5, and one epoch. These are starting
settings, not a promise that the longest context fits an A100 40GB.

## Setup and model selection

Use the existing GPU environment with Python 3.11/3.12. After installing its CUDA
PyTorch wheels, install the training requirements:

```bash
"$VENV_DIR/bin/python" -m pip install -r requirements-training.txt

export MODEL_ID=Qwen/Qwen3-VL-8B-Thinking
export HF_HOME="${HF_HOME:-${SCRATCH:-$PWD/.cache}/tunnel-vision/huggingface}"
export DATA_ROOT="$PWD/data/unidoc_source"
export DATASET="$PWD/data/unidoc_v2"
export TV_PYTHON="$VENV_DIR/bin/python"
```

`MODEL_ID` or `--model-id` selects the base model. To use 2B, change it to
`Qwen/Qwen3-VL-2B-Thinking` and use new run directories. Do not reuse 8B adapters.
The original 8B commit remains the default; other model references are resolved
to a commit SHA and recorded. An adapter automatically supplies its original base
model/revision, and mismatched overrides are rejected.

## First check the inputs, then smoke-test on a GPU

```bash
"$TV_PYTHON" -m tunnel_vision.train --dry-run \
  --train-file "$DATASET/train_clean_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir results/preflight

"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$DATASET/train_distractor_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir results/smoke_sft \
  --max-steps 2 --gradient-accumulation-steps 1
```

Dry-run checks split labels, source-PDF separation, targets, and local file paths;
it does not load model weights or validate GPU memory. Two optimizer steps in a
new smoke directory exercise actual multimodal gradients. Lower
`--max-image-tokens` to 512/256 if necessary, then use the same chosen image budget
for the frozen baseline and all training variants. `--max-context-tokens` is a
hard limit: pages and targets are never silently truncated.

Also smoke-test a small subset containing the longest contexts before the full
job: passing two short examples does not establish worst-case VRAM requirements.

## SFT: same command, different training file

```bash
# Clean-only: 800 questions, each presented four times.
"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$DATASET/train_clean_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir results/sft_clean_8b

# Distractor-aware: the same questions, one clean + three noisy inputs each.
"$TV_PYTHON" -m tunnel_vision.train \
  --train-file "$DATASET/train_distractor_sft.jsonl" \
  --eval-file "$DATASET/val_select.jsonl" \
  --data-root "$DATA_ROOT" --output-dir results/sft_distractor_8b
```

Both files already have 3,200 rows. Keep epochs, accumulation, rank, learning rate,
prompt, image budget and target policy identical. Do not repeat the clean file an
additional four times.

Only assistant completions contribute to loss. With the current answer/citation
targets, the native Thinking prefix is closed as an **unsupervised input prefix**;
neither the prompt nor the closing-thinking tokens receive loss. This trains the
answer stage, not a validated chain of thought or a preference for empty reasoning.
Inference retains the native Thinking prompt. This does not guarantee reasoning
is preserved: measure its behavior. A verified full `target` containing a reasoning
trace and `</think>` instead supervises that supplied trace too. No traces are
invented, and both SFT conditions must follow the same target policy.

Checkpoint/evaluation interval defaults to 100 optimizer steps (`--eval-steps`).
Validation here is teacher-forced loss on the same mixed panel for both models,
not an LLM-judged score. The lowest validation-loss adapter is saved at the run
root; `completed.json` identifies its checkpoint. Up to two checkpoint directories
are retained. You can additionally judge validation generations to assess answer
quality before freezing final model choices. Do not use test judgments to tune.
The run records library versions and GPU details in `training.json`, and successful
attempt wall time and Trainer metrics in `completed.json`. Use Slurm accounting
for the full allocation cost of interrupted attempts.

## Inference: frozen, SFT and DPO use the same runner

```bash
# Frozen validation baseline; use the exact same budgets for trained checkpoints.
"$TV_PYTHON" -m tunnel_vision.infer \
  --manifest "$DATASET/val_select.jsonl" --data-root "$DATA_ROOT" \
  --output-dir results/frozen_8b_val --responses 1

# Change only the adapter and output directory.
"$TV_PYTHON" -m tunnel_vision.infer \
  --manifest "$DATASET/val_select.jsonl" --data-root "$DATA_ROOT" \
  --adapter results/sft_distractor_8b \
  --output-dir results/sft_distractor_8b_val --responses 1
```

For frozen Idis prompting, add `--prompt-variant idis` and choose another output
directory. Final evaluation uses `$DATASET/test.jsonl` (1,152 contexts). LoRA
checkpoints such as `--adapter results/sft_clean_8b/checkpoint-100` also work.
The existing `run_experiment.sh --manifest ...` launcher can submit this inference
runner to Delta; pass adapter/model options after its `--` separator.

## DPO: continue from the distractor-aware SFT adapter

First collect and review responses on **training** contexts and export preferences
using `dataset_creation.export_dpo` (see `dataset_creation/README.md`). The DPO files
must contain reviewed `chosen` and `rejected` responses under an identical input,
with separate validation questions. They do not exist until this collection step.

```bash
"$TV_PYTHON" -m tunnel_vision.train --mode dpo \
  --adapter results/sft_distractor_8b \
  --train-file data/unidoc_v2_dpo/train.jsonl \
  --eval-file data/unidoc_v2_dpo/val.jsonl \
  --data-root "$DATA_ROOT" --output-dir results/dpo_8b \
  --learning-rate 5e-6 --beta 0.1
```

Before optimization, the frozen starting SFT adapter scores each chosen/rejected
completion. These scores are checkpointed in `reference_logps.jsonl`. Training
then updates that adapter using standard sigmoid DPO against the cached SFT
reference. No second 8B model is loaded, and the reference is never replaced by
the changing policy or the bare base model. Partial reference preparation resumes
from cache; retries before the first training checkpoint may restart optimization.

DPO sums completion log probabilities; SFT uses mean completion cross entropy.
Prompt and image tokens never receive either loss. A pair must have reasoning in
both responses or neither, to keep its conditioning prompt consistent. Use a
fresh output directory if the SFT adapter, pairs, model, budgets or settings change.
Infer from `--adapter results/dpo_8b` using exactly the same inference command.

## Resume and Delta

Resume optimizer/scheduler/RNG state with the original arguments plus:

```bash
--resume results/sft_distractor_8b/checkpoint-100
```

Resume checkpoints must belong to the same output directory; configuration and
input hashes must match. New hyperparameters or a 2B base require a new run.
For Delta, invoke the same Python command inside an interactive allocation, or
put it in an `sbatch` script, for example:

```bash
#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=training-%j.out
set -euo pipefail
cd /u/sarun1/Tunnel-Vision
export MODEL_ID=Qwen/Qwen3-VL-8B-Thinking
export HF_HOME="${HF_HOME:-${SCRATCH:-$PWD/.cache}/tunnel-vision/huggingface}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
.venv-gpu-py312/bin/python -m tunnel_vision.train \
  --train-file data/unidoc_v2/train_distractor_sft.jsonl \
  --eval-file data/unidoc_v2/val_select.jsonl \
  --data-root data/unidoc_source --output-dir results/sft_distractor_8b
```

Two hours is an allocation example, not an estimate of full training time. Calibrate
on the smoke run. Install dependencies before submitting and use scratch for images,
model cache and checkpoints. Periodic checkpoints, rather than an emergency save at
walltime termination, determine how much work can be resumed.

## Local judging and metrics

After copying a run directory locally, reuse the existing judge CLI and exact
judge model/rubric across runs. Reference checklists are cached once per question;
opaque grading IDs conceal condition names. Human review and reference-only
limitations are unchanged. No page-faithfulness score is inferred from citations.

`python3 -m tunnel_vision.summarize --run-dir PATH` needs no model calls. Primary
metrics are in `summary.json` → `by_condition`. They average responses within each
context/question and bootstrap canonical source-PDF keys. Citation metrics include
gold-set F1, any actual distractor cited, and any page ID absent from the input.
Infrastructure errors remain unscored; generated missing answers score zero.
Unresolved judgments remain pending. The pooled `overall` is descriptive only.

These changes update implementation fingerprints. Keep the previous code checkout
when resuming historical midpoint inference; existing saved outputs still work for
local judging. Old gold-only manifests continue to be accepted by the new runner.

References: [Trainer](https://huggingface.co/docs/transformers/v5.6.0/en/main_classes/trainer),
[PEFT LoRA](https://huggingface.co/docs/peft/v0.19.0/en/developer_guides/lora),
[DPO objective](https://arxiv.org/abs/2305.18290).
