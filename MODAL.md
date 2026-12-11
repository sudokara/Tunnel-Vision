# SFT and inference on Modal

[run_on_modal.py](run_on_modal.py) follows the `modal.App`, remote Function, and
local entrypoint pattern shown in your getting-started screenshot. It calls the
existing dataset builder, SFT trainer, inference runner, and deterministic summary
command. **It never calls an LLM judge or starts DPO.**

## 1. Install and sign in locally

Run from a fresh checkout of this updated repository. Your local machine needs
Python and the Modal client; it does **not** need CUDA, PyTorch, or the dataset.

```bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
python -m pip install --upgrade modal
python -m modal setup
modal token info
```

The setup command opens browser authentication, matching your screenshot. It
authenticates Modal, separately from Hugging Face or Codex.
[Modal getting started](https://modal.com/docs/guide/getting-started).

For authenticated Hugging Face downloads, keep `HF_TOKEN` set in this terminal.
If it is not already set, enter it without putting the value in shell history:

```bash
printf 'HF token (hidden): '
read -r -s HF_TOKEN
export HF_TOKEN
printf '\n'
```

The launcher passes it through a Modal Secret, which becomes a remote environment
variable. It is not copied into the source image, logs, or output files. A blank
token permits anonymous downloads, subject to Hub rate limits.
[Modal Secrets](https://modal.com/docs/guide/secrets).

## 2. How code and data reach Modal

| Item | Transfer and location |
|---|---|
| Local code | The client sends `tunnel_vision/`, `dataset_creation/`, and the two training requirements files to the remote image under `/app`. You do not need to push to GitHub first. |
| Python dependencies | Modal builds a Python 3.11 image with the repository's pinned CUDA PyTorch wheels and training requirements. Later runs reuse cached image layers. |
| QA metadata and page images | The CPU preparation function downloads the pinned Hugging Face dataset directly into the persistent Volume. No dataset ZIP or Colab/Drive upload is required. |
| Base model | The first GPU job downloads the selected Qwen model into the Volume's Hugging Face cache; later jobs reuse it. |
| Training and inference output | Written directly into the Volume, outside the container's temporary filesystem. |

Only the selected code directories/files are sent; local `data/`, `results/`,
`.git`, virtual environments, and the root `.env` are not uploaded. Keep the
source checkout/commit used for a run: resuming checks implementation hashes.
The launcher uses Modal's documented local-file image methods.
[Modal Images](https://modal.com/docs/guide/images).

The Volume is named **`tunnel-vision-experiments`**, created automatically as
version 2 and mounted at **`/storage`**. It survives individual jobs and local
terminal disconnections. There is no Google Drive connection in this workflow.
[Modal Volumes](https://modal.com/docs/guide/volumes).

## 3. Prepare the dataset once, without a GPU

```bash
modal run --detach run_on_modal.py --stage prepare
```

Wait for preparation to finish successfully before starting the GPU job. The
terminal prints an app URL; use that page for progress/logs. Preparation creates
the same 800/96/128-question splits as `TRAINING.md`, downloads all 5,615 referenced
images, and verifies them. Data is stored at:

```text
/storage/data/unidoc_source/       QA metadata and original images
/storage/data/unidoc_v2/           Frozen JSONL manifests and dataset metadata
/storage/huggingface/              Shared model/Hub cache
/storage/logs/prepare.log          Preparation terminal output
```

Check completion from your terminal:

```bash
modal volume get tunnel-vision-experiments /data/unidoc_v2/image_verification.json -
```

Look for `"status": "complete"`. This file also records the dataset fingerprint;
GPU jobs check that it matches `dataset.json`. Rerunning preparation reuses cached
downloads. Do not run preparation concurrently with another preparation job.
Do not edit/resample the manifests between model conditions.

`--detach` keeps the submitted remote call alive when your local client
disconnects. Use it for the long-running commands below too; this is a batch job,
so `modal deploy` is not needed.
[Modal run](https://modal.com/docs/cli/latest/run).

## 4. Smoke-test SFT and inference

The default GPU is **one A100-80GB**, with BF16 weights and no quantization or CPU
offload. GPU memory still needs calibration. The smoke stage trains for two
optimizer steps on the longest two input rows in each selected split, then
generates responses on those validation rows:

```bash
modal run --detach run_on_modal.py --stage smoke \
  --name clean8b_smoke --variant clean
```

Smoke inference is capped at 256 new tokens; truncated answers are expected and
are not a quality result. Inspect the logs, checkpoint files, and generated rows
before submitting a full run. Use a separate name for the full experiment.

Choose a different GPU by setting the local environment variable **before**
running the Modal command:

```bash
export TV_MODAL_GPU=H100
modal run --detach run_on_modal.py --stage smoke \
  --name clean8b_h100_smoke --variant clean
```

For a smaller model, add `--model Qwen/Qwen3-VL-2B-Thinking` and use a new name.
Use `--precision fp16` on a GPU without BF16 support. Supported GPU identifiers
include `A100-80GB`, `A100-40GB`, `H100`, `L4`, and `T4`; request a single GPU.
[Modal GPU documentation](https://modal.com/docs/guide/gpu).

## 5. Train clean SFT or distractor SFT

```bash
modal run --detach run_on_modal.py --stage train \
  --name clean8b_v1 --variant clean --questions 16 --responses 1
```

After SFT succeeds, the **same GPU function automatically runs validation
inference in a new Python process**, so the training model does not remain in GPU
memory. Sixteen questions from `val_select.jsonl` means **48 contexts**: clean,
random-2-middle, and nearby-2-middle for each question. One response per context
is generated. `--questions` controls inference only; training still uses all
3,200 SFT rows. The order is fixed by the frozen manifest, not a fresh sample.

### Noisy (distractor-aware) SFT

Reuse the same prepared dataset and base model. Noisy SFT is a separate run from
the frozen base, not continued training from the clean-SFT adapter. Its
`train_distractor_sft.jsonl` contains the same 800 questions and 3,200 targets:
800 clean contexts, 1,200 with random distractors, and 1,200 with nearby
distractors. Each question appears once clean and once with 1, 2, and 4 added
pages; gold positions cycle through valid beginning/middle/end choices.
Original answers and gold evidence remain the targets.

First test the longer noisy inputs in their own smoke run. After it completes
successfully, submit the full experiment:

```bash
modal run --detach run_on_modal.py --stage smoke \
  --name distractor8b_smoke --variant distractor

modal run --detach run_on_modal.py --stage train \
  --name distractor8b_v1 --variant distractor --questions 16 --responses 1
```

Keep the model, GPU, precision, token budgets, and training settings the same as
the clean run. Both use `val_select.jsonl` for checkpoint selection and subsequent
inference. Noisy inputs are longer, so matched target counts do not imply equal
runtime. Dataset preparation does not need to be repeated.

Results and checkpoints go to `/storage/runs/distractor8b_v1/`. Download the
adapter, checkpoints, logs, and inference outputs together:

```bash
mkdir -p downloads/clean8b_v1
modal volume get tunnel-vision-experiments \
  /runs/distractor8b_v1 ./downloads/distractor8b_v1
```

If interrupted, replace `checkpoint-100` below with a finished checkpoint from
that noisy run, keeping the original source and settings:

```bash
modal run --detach run_on_modal.py --stage train \
  --name distractor8b_v1 --variant distractor --questions 16 --responses 1 \
  --resume checkpoint-100
```

If noisy SFT completed and only inference needs to be resumed, use:

```bash
modal run --detach run_on_modal.py --stage infer \
  --name distractor8b_v1 --variant distractor --questions 16 --responses 1
```

The two conditions use the same original training questions, with matched target
counts. Defaults are rank-16 language-model LoRA, learning rate `2e-5`, one epoch,
microbatch one, accumulation eight, and checkpoints/evaluation every 25 optimizer
steps. The trainer retains up to two checkpoint directories and saves its best
validation-loss adapter at `train/`. Targets supervise answers/citations, without
verified reasoning traces. See [TRAINING.md](TRAINING.md) for that distinction.

Both stages accept `--model`, `--precision`, `--context-tokens` (default 32,768),
`--image-tokens` (1,024), and `--max-new-tokens` (8,192 for full inference). Keep
the model, budgets, prompts and optimization settings matched across conditions.
Other optimization settings use the shared trainer's defaults; edit the launcher
command if changing them, and choose a new run name.

GPU functions have a 24-hour timeout including training and inference, with no
automatic retries. This is a timeout ceiling, not an estimated runtime. Modal
currently permits function timeouts up to 24 hours.
[Modal timeouts](https://modal.com/docs/guide/timeouts).

## 6. Where results and model checkpoints are stored

For `--name clean8b_v1`:

```text
tunnel-vision-experiments Volume
└── runs/clean8b_v1/
    ├── inputs/                         Exact training/validation/inference rows
    ├── train/
    │   ├── adapter_model.safetensors    Trained LoRA weights
    │   ├── adapter_config.json          Base model ID/revision and LoRA settings
    │   ├── ...                         Saved processor/tokenizer files
    │   ├── training.json               Configuration, hashes, environment
    │   ├── completed.json              Steps, best checkpoint/loss, wall time
    │   └── checkpoint-*/               Adapter + optimizer/scheduler/RNG states
    ├── inference/
    │   └── val_q16_r1_t8192/
    │       ├── manifest.jsonl
    │       ├── run.json
    │       ├── predictions.jsonl       Answers, citations, reasoning, timings
    │       ├── attempts.jsonl
    │       └── ...                     summary.json and deterministic metric files
    └── logs/                           Preflight, training, inference output
```

The inference folder name records the **actual** number of selected questions,
responses/context, and generation-token budget. The semantic scores remain
pending until you explicitly judge locally. No Codex login is used on Modal.

The launcher commits the Volume after training and in cleanup, including on
ordinary subprocess failures. Modal also makes background commits. Hard stops
can lose recent writes; inspect checkpoint contents before resuming. Do not run
two jobs writing the same run name. Volume storage remains billable after a job
stops; download your artifacts before deciding what to retain.

## 7. Download the trained model and inference results

List the completed run, then download the entire directory:

```bash
modal volume ls tunnel-vision-experiments /runs/clean8b_v1
mkdir -p downloads
modal volume get tunnel-vision-experiments /runs/clean8b_v1 ./downloads/clean8b_v1
```

Create the destination directory **before** `get`. Directory downloads are
recursive automatically; `get` does not need `-r`. The local result includes the
remote directory's basename: this example creates
`downloads/clean8b_v1/clean8b_v1/`. A nonexistent destination can be interpreted as
a single filename by the CLI, so do not omit `mkdir -p`.
This includes the trained adapter, optimizer checkpoints, input manifests, logs,
and inference outputs. It excludes the large shared dataset/base-model cache.
[Modal Volume CLI](https://modal.com/docs/cli/latest/volume).

To download the model folder and inference outputs separately:

```bash
mkdir -p downloads/clean8b_v1-model downloads/clean8b_v1-inference
modal volume get tunnel-vision-experiments \
  /runs/clean8b_v1/train ./downloads/clean8b_v1-model
modal volume get tunnel-vision-experiments \
  /runs/clean8b_v1/inference ./downloads/clean8b_v1-inference
```

The trained model is a **LoRA adapter**, not a duplicated or merged 8B base model.
Keep the whole `train/` folder for the processor, adapter metadata, and resume
states. Load it with the existing runner using
`--adapter ./downloads/clean8b_v1/clean8b_v1/train`; the pinned base model is fetched from
Hugging Face as needed on the GPU machine where you run inference.

For local judging, point the existing judge command at the downloaded inference
run, for example `./downloads/clean8b_v1/clean8b_v1/inference/val_q16_r1_t8192`.
Follow [local judging setup](README.md#local-judging-with-your-codex-subscription)
on the machine where you are signed into Codex.

## 8. Resume training or rerun inference

First list saved checkpoints:

```bash
modal volume ls tunnel-vision-experiments /runs/clean8b_v1/train
```

Choose a finished checkpoint containing `trainer_state.json`, adapter files,
optimizer, scheduler, and RNG state. Rerun the original command with the **same
source and settings**, adding its folder name:

```bash
modal run --detach run_on_modal.py --stage train \
  --name clean8b_v1 --variant clean --questions 16 --responses 1 \
  --resume checkpoint-100
```

There is no emergency checkpoint at timeout. Work since the last saved/committed
checkpoint may be lost. If SFT finished but inference failed or timed out, use
the inference-only stage instead of retraining:

```bash
modal run --detach run_on_modal.py --stage infer \
  --name clean8b_v1 --questions 16 --responses 1
```

This uses `runs/clean8b_v1/train`, reuses the inference manifest, and skips already
saved responses. Failed recorded responses remain visible; inspect their errors
before choosing a new inference configuration. Reuse the original `--model`,
precision and token budgets if you changed them from defaults.

For the full validation panel, set `--questions 96` (288 contexts). After freezing
all choices, `--eval-split test --questions 128` selects the full test panel
(1,152 contexts). Extra inference runs use separate folders under the same run.

### Run the frozen base and both SFT models on the test set

Use the updated `run_on_modal.py`: `--stage base` runs the frozen model without
an adapter; `--stage infer` loads the adapter saved under the chosen run's `train/`.
The following launches three independent detached runs, each on one A100 80 GB:

```bash
mkdir -p output/modal-logs
export TV_MODAL_GPU=A100-80GB

nohup modal run --detach run_on_modal.py --stage base \
  --name base8b_v1 --eval-split test --questions 128 --responses 1 \
  > output/modal-logs/base_test.log 2>&1 &

nohup modal run --detach run_on_modal.py --stage infer \
  --name clean8b_v1 --eval-split test --questions 128 --responses 1 \
  > output/modal-logs/clean_test.log 2>&1 &

nohup modal run --detach run_on_modal.py --stage infer \
  --name distractor8b_v1 --eval-split test --questions 128 --responses 1 \
  > output/modal-logs/distractor_test.log 2>&1 &
```

Both SFT training runs must already have completed. Dataset preparation and
training are not repeated. Shared defaults are Qwen3-VL-8B-Thinking, BF16,
32,768 context tokens, 1,024 image tokens per page, and 8,192 generated tokens.
Each model gets the same 128 questions and nine context variants: 1,152 responses
per model, 3,456 across all three. No judging is invoked.

Each remote run writes into the persistent `tunnel-vision-experiments` Volume:

```text
/storage/runs/base8b_v1/inference/test_q128_r1_t8192/
/storage/runs/clean8b_v1/inference/test_q128_r1_t8192/
/storage/runs/distractor8b_v1/inference/test_q128_r1_t8192/
```

Use `tail -f output/modal-logs/base_test.log` (or the other log names) to find
the app links and follow progress. `modal app list` lists all apps. Parallel
execution depends on workspace GPU limits and available capacity. `--detach`
keeps submitted cloud runs alive after the client exits; `nohup` also protects
the local submission/logging processes when the terminal closes.
[Detached apps](https://modal.com/docs/guide/apps#ephemeral-apps).

The runner has a 24-hour timeout per call. If a run times out, rerun that same
command to resume saved responses. Keep each run name, settings, and code fixed
when resuming, and do not launch duplicate workers for the same output folder.

## Operational checks

- GPU use requires an account with billing enabled. Check current
  [Modal pricing](https://modal.com/pricing); no fixed runtime/cost is assumed here.
- Stop an unwanted running app using its dashboard page. Closing the terminal
  does not cancel a detached job.
- Keep outputs separate per model/condition. No data, model weights, tokens or
  downloaded run directories need to be committed to Git.
- This launcher has offline tests; actual Modal image builds, GPU memory fit,
  and a paid cloud run still need the smoke test on your account.

The launcher and CLI options were checked locally with Modal SDK 1.6.4.
