# Page-masking experiment

Run from the **repository root**, keeping both `page_masking/` and
`reasoning_budget/` in the checkout. They share the existing inference stack and
the Modal setup in `page_masking/modal_common.py`. No training or judging is
launched automatically.

## Fresh Modal workspace: setup once for both experiments

```bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
pip install modal==1.6.4
modal setup --profile interpretability
modal profile activate interpretability
export TV_MODAL_VOLUME=tunnel-vision-interpretability
export TV_MODAL_GPU=A100-80GB
export HF_TOKEN="hf_your_token"
```

Select the intended workspace during authentication. Use your own token; do not
commit it. The launcher passes `HF_TOKEN` as a runtime Secret. An empty/unset
token is supported for public downloads, with lower Hub rate limits.

The first launch uploads the code, requirements, and `testing/` automatically;
there is no dataset ZIP to upload. Both apps create/reuse one persistent v2
Volume **in the selected workspace**. Nothing is copied from another workspace
implicitly. GPU and Volume names can be changed with the environment variables
above; keep them consistent across commands.

```bash
modal run page_masking/run_modal.py --stage prepare
```

This CPU-only stage reconstructs the **evaluation dataset**, not the unused
training splits. It fetches pinned UniDoc-Bench QA metadata, verifies the frozen
question/reference/page mappings in `testing/test_manifest.jsonl`, and downloads
its **217 images**. The original 32 questions, nine contexts, references, donor
pages and page order are retained. No new sampling or preferences are generated.
The dataset revision is `2e22c592438d1e52c39bd769aab2901d596af746`.

Wait for prepare to finish before running a GPU job. Prepare can also use
`--detach`. Repeating it reuses completed data without downloading it again;
interrupted downloads reuse the Hugging Face cache. Training/evaluation runs only
read this dataset. Prepare via the reasoning launcher performs exactly the same
step, so **do not prepare both simultaneously**.

## Supply the trained adapters

The base model downloads from Hugging Face and is cached automatically. Clean
SFT, distractor SFT and DPO adapters must be copied from their original workspace
or supplied by a teammate. These inference experiments do not recreate training.

For example, if your existing Modal profile is named `old_workspace`:

```bash
mkdir -p local_adapters/clean local_adapters/distractor
modal volume get tunnel-vision-experiments /runs/clean8b_v1/train/adapter_config.json local_adapters/clean/adapter_config.json --profile old_workspace
modal volume get tunnel-vision-experiments /runs/clean8b_v1/train/adapter_model.safetensors local_adapters/clean/adapter_model.safetensors --profile old_workspace
modal volume get tunnel-vision-experiments /runs/distractor8b_v1/train/adapter_config.json local_adapters/distractor/adapter_config.json --profile old_workspace
modal volume get tunnel-vision-experiments /runs/distractor8b_v1/train/adapter_model.safetensors local_adapters/distractor/adapter_model.safetensors --profile old_workspace

modal volume put tunnel-vision-interpretability local_adapters/clean /adapters/clean
modal volume put tunnel-vision-interpretability local_adapters/distractor /adapters/distractor
```

Replace the old profile/run paths with the actual ones. The two files must be
from the **same completed adapter or checkpoint**. The root of an existing
completed `train/` contains its validation-selected adapter. Upload only these
two files to avoid copying optimizer states and every checkpoint. For DPO,
obtain its actual adapter files, place them in `local_adapters/dpo`, then run:

```bash
modal volume put tunnel-vision-interpretability local_adapters/dpo /adapters/dpo
```

The upload destination must directly contain `adapter_config.json` and
`adapter_model.safetensors`. Adapter fingerprints and base-model compatibility
are checked by the existing runtime. Do not substitute a new smaller base model
under an 8B adapter: use a matching trained adapter or evaluate that model frozen.

## Smoke test, then background runs

```bash
modal run --detach page_masking/run_modal.py --stage run \
  --name smoke_base --questions 1 --conditions nearby_2_middle --max-new-tokens 128
```

A small token limit is only a wiring test; truncated answers are expected.
Inspect its log and predictions before using normal generation limits.

```bash
modal run --detach page_masking/run_modal.py --stage run --name mask_base16 --questions 16
modal run --detach page_masking/run_modal.py --stage run --name mask_clean16 --questions 16 --adapter adapters/clean
modal run --detach page_masking/run_modal.py --stage run --name mask_distractor16 --questions 16 --adapter adapters/distractor
modal run --detach page_masking/run_modal.py --stage run --name mask_dpo16 --questions 16 --adapter adapters/dpo
```

Launch only the models you have adapters for. Separate invocations can run in
parallel if the workspace has sufficient GPU concurrency and credits. Each
`--detach` invocation survives a disconnected laptop; launching it does not keep
your Mac awake. No extra local shell `&` is required.

Defaults: 16 fixed questions; `random_2_middle,nearby_2_middle`; one response;
BF16; A100 80GB; 32,768 context tokens; 1,024 image tokens/page; 8,192 total output
tokens; temperature 0.7; top-p 0.95; response seed 1001. `--model` is configurable;
8B defaults to the same pinned revision used for the poster. `--questions` can be
increased up to 32; it counts **unique questions**, not generated examples.
The default panel produces **238 responses per model**, because each context
gets several interventions. `--responses 3` repeats every condition with three
paired sampling seeds, tripling that count.

For each context we generate:

- `original`: unchanged pages.
- `sham`: all pages resaved as lossless RGB PNGs with identical decoded pixels.
- `mask_gold`: all annotated gold pages replaced with solid white images.
- `mask_distractors`: all added pages replaced with solid white images.
- `mask_page_N`: each individual page masked separately; skip duplicates of the
  all-gold/all-distractor mask when that group contains a single page.

All slots, page identifiers, image dimensions, question text and references are
preserved. The single-distractor masks are the non-gold controls. Comparing the
same interventions on random and nearby contexts tests distractor-specific
sensitivity. Reference answers and intervention labels never enter the prompt.
Masks/shams are saved as real PNGs so later review shows the actual inputs.

## Storage, download, resume and local judging

In the selected workspace's persistent Volume:

```text
/data/evaluation/                 verified frozen manifest and preparation state
/data/unidoc_source/              pinned source pages and QA metadata
/data/unidoc_source/interventions/ white/sham PNGs
/huggingface/                     cached base-model weights
/adapters/                       uploaded existing adapters
/runs/page_masking/<name>/        predictions, manifest, run config, attempts, logs,
                                 saved inputs and unjudged summary
```

These files survive completed GPU runs. Storage is billed separately from
compute; no new trained checkpoints are produced by these experiments.
Predictions are appended and flushed after every response. Rerun the exact same
command/name to skip completed responses; add `--retry-failed` for recorded
inference errors. A changed configuration, source code or adapter requires a new
name. Each GPU invocation has a 24-hour limit, so resume if needed. Avoid two
concurrent jobs writing the same run name.

Download an example run and the shared images, after it finishes:

```bash
mkdir -p downloads/interventions
modal volume get tunnel-vision-interpretability /runs/page_masking/mask_distractor16 downloads/interventions/mask_distractor16
modal volume get tunnel-vision-interpretability /data/unidoc_source downloads/interventions/data

python3 -m tunnel_vision.judge \
  --run-dir downloads/interventions/mask_distractor16 \
  --backend codex --judge-model gpt-6.1-sol \
  --claims-cache testing/reference_claims.jsonl --batch-size 5
python3 -m tunnel_vision.review \
  --run-dir downloads/interventions/mask_distractor16 \
  --data-root downloads/interventions/data
```

Use the existing signed-in local Codex environment for judging, not necessarily
the lightweight Modal CLI venv. After exporting reviews from the HTML:

```bash
python3 -m tunnel_vision.adjudicate \
  --run-dir downloads/interventions/mask_distractor16 --audit-file /path/to/human_review.jsonl
python3 -m tunnel_vision.summarize --run-dir downloads/interventions/mask_distractor16
```

`summary.json` / `question_metrics.jsonl` retain separate intervention variants.
Compare each intervention with its paired original within question and source
context; average repeated seeds before source-document bootstrap comparisons.
Do not treat 238 responses as 238 independent questions. A per-question change
heatmap and a model-level plot of mask-gold versus mask-distractor effects are
the intended follow-up analyses, once judging/review is complete.

Important: `gold_page_ids` remain the original annotation, even when those pages
are blanked. Thus evidence F1 measures persistence of annotated citations, not
whether the cited content remains visible. `visible_gold_page_ids` records what
is still available. Answer scores compare against the original reference;
abstaining after gold removal can be sensible even though that benchmark score
falls. Masking changes the input distribution, so interpret it as sensitivity
evidence rather than proof of an internal mechanism.

Modal references: [Volumes](https://modal.com/docs/guide/volumes),
[detached runs](https://modal.com/docs/guide/developing-debugging#detached-mode).
