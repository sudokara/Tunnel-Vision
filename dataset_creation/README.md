# Creating the clean and noisy dataset

Two small Python scripts, reusing the loader, page IDs, and image downloader in
`tunnel_vision/prepare.py`:

- `build.py` selects questions, creates context variants, and optionally downloads images.
- `export_dpo.py` exports reviewed preference pairs after model responses have been collected.

Neither script calls a model, an LLM judge, or a paid API. Run commands from the
**repository root**, with Python 3.11 or 3.12. No GPU is needed for dataset creation.

## Run it

```bash
python3 -m pip install -r dataset_creation/requirements.txt
python3 -m dataset_creation.build
```

The first command installs only dataset dependencies. The second downloads the
eight small, pinned QA Parquet files and writes manifests under `data/unidoc_v2/`.
Images are not downloaded by default. Download and verify all referenced images:

```bash
python3 -m dataset_creation.build --download-images
```

Both commands use `data/unidoc_source/` as the shared metadata/image cache. Existing
downloads are reused. If Hugging Face rate-limits anonymous requests, set
`HF_TOKEN` in your environment or sign in with `hf auth login`, then rerun.
Never commit tokens. A missing or corrupt image fails preparation; it is not
silently omitted. `image_verification.json` says `complete` only after every
referenced PNG passes verification. Check it before starting a GPU job. The current
default manifests reference **5,615 distinct images**; this is a larger download
than the QA metadata and is deliberately a separate step.

To use another cache/output location, e.g. on Delta:

```bash
python3 -m dataset_creation.build \
  --data-root /YOUR/SCRATCH/unidoc_source \
  --output-dir /YOUR/SCRATCH/unidoc_v2 \
  --download-images
```

If metadata is already downloaded, avoid Hub access with
`--qa-dir data/unidoc_source/data`. For a small smoke dataset, use a new directory:

```bash
python3 -m dataset_creation.build \
  --train 32 --val 16 --test 24 \
  --output-dir data/unidoc_smoke
```

## How construction works

1. **Load the pinned original release.** Reuse `tunnel_vision.prepare.load_qa`:
   1,600 questions across eight domains, with original questions, reference answers,
   evidence pages, and full document page lists.
2. **Exclude previous evaluation documents.** Reconstruct the original seed-42,
   200-question held-out pool and include documents in `results/*/manifest.jsonl`
   and `data/unidoc/held_out_documents.json`. Use `--exclude-documents PATH` to
   include a previous held-out-documents file stored elsewhere. Only IDs are read;
   old predictions and noisy scores play no role in construction.
3. **Filter structurally eligible questions.** Require one source document and at
   least four non-gold pages. No filtering uses model correctness. Exclusion
   reasons are saved. This requirement narrows the study to documents supporting
   the chosen distractor counts; it is not a representative sample of all documents.
4. **Select document groups.** Take test, validation, then training groups, using
   the existing seeded domain/modality ordering. Related questions stay in the
   same split. PDFs with the same document number under different domain folders
   are treated as one source; donor pages are deduplicated by PDF and page number.
   If a document crosses a size boundary, unused sibling questions
   cannot enter another split. Balance is approximate, not an exact quota.
5. **Choose distractors from the same split.** Random pages come from other selected
   documents; nearby pages come from the question's document, ordered by minimum
   original page-number distance to any gold page. All distractors are non-gold
   and unique. A fixed per-question seed makes the choices reproducible.
6. **Insert the entire gold block.** Keep every original gold page, in its original
   relative order. Beginning/middle/end changes only the block's location. Middle
   requires at least two distractors. Clean contexts use `gold_only`.
7. **Write JSONL and freeze it.** Each context has an ID and the ordered page list.
   `dataset.json` records hashes, exclusions, seed, revision, counts, and balance.
   Rerunning identical inputs is safe; changes require a new output directory.
   Save/copy these frozen files for experiments rather than resampling per model.

Builder version 2 writes only the files listed below. If your directory was
created by an earlier builder, choose a new `--output-dir` (for example
`data/unidoc_v3`) and point training/inference at it. Existing frozen directories
are never migrated or overwritten; downloaded images in the shared cache are reused.

The actual default split built locally is:

| Split | Questions | Source documents |
|---|---:|---:|
| Train | 800 | 582 |
| Validation | 96 | 51 |
| Test | 128 | 65 |

All source and random-donor documents are split-disjoint, including cross-domain
copies. The release has 1,028 domain/document path IDs but 1,012 distinct PDF
numbers. The 187 previously reserved PDF numbers (193 path IDs, including copies)
are excluded from every new split. Domain/modality counts and
the exact document IDs are available in `dataset.json` and `split_documents.json`.
Changing the previous-evaluation files can change exclusions, so retain that
provenance with the frozen dataset.

## Training and evaluation files

| File in `data/unidoc_v2/` | Default rows | Use |
|---|---:|---|
| `questions.jsonl` | 1,024 | Original selected questions, split labels, and full page lists |
| `train_clean_sft.jsonl` | 3,200 | Each of 800 clean contexts presented four times |
| `train_distractor_sft.jsonl` | 3,200 | Each question once clean and once at each distractor count: 1, 2, 4 |
| `val.jsonl` | 864 | Nine evaluation variants per validation question |
| `val_select.jsonl` | 288 | Clean, random-2-middle, nearby-2-middle for checkpoint selection |
| `test.jsonl` | 1,152 | Same nine variants per held-out test question |
| `train_dpo_contexts.jsonl` | 2,400 | Noisy training inputs for response/preference collection |
| `val_dpo_contexts.jsonl` | 768 | Noisy validation inputs for preference validation |
| `excluded_questions.jsonl` | 525 currently | Questions excluded by prior-document reservation or page-count eligibility |

In distractor-aware SFT, random/nearby assignment alternates across questions and
counts after a seeded shuffle, avoiding coupling to the domain order. Each
question sees both types. Gold positions cycle through valid choices.
Thus the default training set has 800 clean, 1,200 random, and 1,200 nearby rows.
Clean-SFT has the same question frequencies and number of supervised targets;
input-token compute differs. Do not additionally repeat the clean file four times
in a trainer: its four presentations are already materialized.

The nine evaluation variants are:

1. Clean.
2. Random-1, random-2, random-4, with gold first.
3. Nearby-2 with gold first.
4. Random-2 with gold middle and last.
5. Nearby-2 with gold middle and last.

The random pages are nested across counts. The exact same pages are used across
position variants. This is a small controlled grid, not the full factorial of all
types/counts/positions. All variants of a question are correlated: report results
by condition and bootstrap source documents, not individual variant rows.

## What a context row means

Each row contains the original question/reference, `question_id`, and `split`, plus:

- `example_id`: unique training/evaluation row ID.
- `variant_id`: e.g. `random_2_middle`; clean repetitions also have `repeat_index`.
- `context_image_paths`, `context_page_ids`: the ordered **model input** pages.
- `gold_image_paths`, `gold_page_ids`: original evidence **labels**.
- `page_roles`: aligned gold/random/nearby labels, **never model input**.
- `num_distractors`, `distractor_type`, `gold_position`, `gold_page_indices` (zero-based).
- `source_document_ids`: original domain/document IDs providing gold evidence.
- `source_document_keys`: PDF numbers shared by cross-domain copies; use these
  for grouping questions and document-bootstrap intervals.
- `context_document_ids`, `context_document_keys`: all source/donor documents,
  using original IDs and canonical PDF numbers respectively.
- `target`: original reference answer and gold page IDs in answer/evidence tags.

The final-answer target is copied from the dataset; no reasoning traces are
invented. Verified model-generated traces can be collected later using training
questions only, with the same target policy in both SFT variants.

The shared `tunnel_vision.infer` runner now supports these multi-variant files:
it keys results by `example_id`, loads `context_image_paths`, and displays
`context_page_ids`. It also loads SFT/DPO adapters. See `training/README.md` for
commands and the shared LoRA trainer. Input construction follows this pattern:

```python
from pathlib import Path
from PIL import Image
from tunnel_vision.prompts import build_messages

images = []
for relative_path in row["context_image_paths"]:
    with Image.open(Path(data_root) / relative_path) as image:
        images.append(image.convert("RGB"))
messages = build_messages(row["question"], list(zip(row["context_page_ids"], images)))
target = row["target"]  # supervised output; never append this to evaluation inputs
```

Random/nearby distractors are automatically **non-gold according to annotations**,
not semantically verified as irrelevant. Rows say `distractor_verification:
annotation_only`. Human-audit a fixed sample before freezing the scientific
evaluation: incomplete evidence annotations can leave useful information on a
nominally non-gold page. Approval changes should produce a new dataset version.

## DPO: export real reviewed responses, not fabricated negatives

The builder supplies inputs, not completed preference pairs. Later, generate
responses on `train_dpo_contexts.jsonl` and review the chosen/rejected pair locally.
Use validation contexts for separate validation pairs, never test questions.
Target roughly 300-500 good training pairs; the exporter does not force a quota.

Each approval record needs:

```python
from tunnel_vision.common import digest
review = {
    "example_id": row["example_id"],
    "context_hash": digest(row),  # exact row from *_dpo_contexts.jsonl
    "chosen": "<answer>verified answer</answer><evidence>[\"exact gold page ID\"]</evidence>",
    "rejected": "<answer>actual model mistake</answer><evidence>[\"cited page ID\"]</evidence>",
    "reason": "Human explanation of why the preferred answer is supported and the rejected one is wrong.",
    "approved": True,
}
```

```bash
python3 -m dataset_creation.export_dpo \
  --dataset-dir data/unidoc_v2 \
  --reviews /path/to/reviewed_pairs.jsonl \
  --output-dir data/unidoc_v2_dpo
```

The exporter validates the frozen context hash, training/validation membership,
distinct responses, answer/evidence format, preferred gold citations, and an
explicit human approval/reason. It keeps at most one pair per question and refuses
to overwrite a different preference dataset. Semantic correctness still depends
on the human review; formatting checks cannot establish it.

## Checks

```bash
python3 -m pytest dataset_creation/test_build.py -q
```

Offline tests cover document isolation, old-document exclusion, deterministic
selection, matched SFT exposure, gold preservation, nested counts, controlled
positions, split-safe distractors, image-byte verification,
frozen outputs, and DPO input hashes/test exclusion.

This is a custom split of an evaluation benchmark, not official UniDoc-Bench
train/test performance. No training or judging is bundled into dataset creation.
