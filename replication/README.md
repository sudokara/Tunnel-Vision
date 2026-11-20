# Tunnel Vision: Idis replication (baseline)

Replicates the **attribute-guiding prompt** result from Bae et al., *Understanding the Effects of
Distractors on Reasoning Vision-Language Models* (arXiv:2511.21397, Sec. 6.3, Table 10, Fig. 8):
a frozen reasoning VLM with the task prompt (**base**) vs. the same model told to reason only from the
main object's own attributes (**strategy**).

## What can and cannot be replicated (read this first)

| Target in paper | Data available? | Status |
|---|---|---|
| **Table 10: Waterbirds**, aligned / conflicting / overall accuracy + reasoning length, 4 models | Yes (public group_DRO release) | **Primary replication target.** Exact numbers to compare against. |
| Fig. 8: Idis-perception accuracy w/o → w/ prompt | Partly | The paper doesn't say which distractor condition Fig. 8 uses. |
| Idis-perception, original (no distractor) | Yes (ImageNet-9 original/val, 4,050 images) | Reproducible. |
| Idis-perception, **typographic** distractors | Yes, rebuilt with the authors' own `typographic_overlay.py` | Reproducible; gives a real "distractor hurts → prompt helps?" test on Idis itself. |
| Idis-perception, visual distractors (aligned / conflicting / irrelevant, counts 1-4) | **Yes** -- the authors' official pre-built release, `huggingface.co/datasets/Vail-2000/Idis` (MIT, 109,014 rows / 75.4GB, covers Idis-perception + Idis-math) | `repl/download_idis_visual.py` + `repl/prepare_idis_visual.py` built and tested against the real dataset (download, prep, and `score.py`'s grouping all verified on a real slice). `run_vllm.py` needs no changes -- it already takes any question-file/image-root. Not yet wired into `run_replication.py`'s automatic pilot/full flow; run the two scripts manually for now. |
| Idis-math (visual / typographic / textual distractors) | Yes, same HF release | Not built at all -- a different task family (MathVerse-based), would need its own prep + scoring, not just a rerun of existing code. |

**Correction (2026-11-20):** an earlier version of this README said the Gemini-edited visual-distractor
images were unreleased, based on a stale `data/` README in the authors' repo that still says
"TODO (hosting link to be added)." Their top-level README (updated 2025-09-17) links the actual release
above. This means Figures 1, 3, 4, and 11 in the paper, and all of Idis-math, are no longer blocked by
missing data -- they're blocked only by not-yet-written code (a new prep script for the HF dataset's
layout, and a separate math-scoring pipeline for Idis-math). Not yet implemented; current replication
target is still just Waterbirds + Idis-perception original/typographic (Table 10 / Fig. 8), scoped to
what fits the compute/time available so far.

So our replication table today is Waterbirds (exact match to Table 10) plus Idis-perception
original and typographic (the paper's construction, with our own base-vs-strategy numbers). The proposal's
claim that Idis is on HuggingFace was in fact correct -- the midway report's Dataset section does not need
correcting on that point.

## Layout

```
repl/prepare_waterbirds.py   metadata.csv -> question JSONL (default: all 11,788 images, see below)
repl/prepare_imagenet9.py    ImageNet-9 original + authors' typographic overlay -> question JSONLs
repl/run_vllm.py             batched vLLM inference, official prompts / chat templates / 512x512 resize
repl/score.py                official answer extraction + Wilson CIs + paired McNemar + paper-vs-ours table
repl/plot.py                 accuracy / reasoning-length bar charts (base vs strategy) from scores.csv
repl/download_data.py        Waterbirds + ImageNet-9 (also called automatically by run_replication.py if missing)
repl/download_idis_visual.py Idis-perception visual distractors (aligned/conflicting/irrelevant), huggingface.co/datasets/Vail-2000/Idis
repl/prepare_idis_visual.py  visual_distractor/ tree -> perception_visual.jsonl (not yet wired into run_replication.py)
repl/run_replication.py      end to end (SLURM-ready) -- Waterbirds + original/typographic only so far
third_party/idis_official/   authors' code (MIT), unmodified, commit in SOURCE.txt
```

## Run

```bash
pip install -r requirements.txt
# run_replication.py downloads whatever's missing automatically (~770 MB on first run);
# `python -m repl.download_data` also works standalone if you just want the data.
#
# nlp.stanford.edu (the Waterbirds host) has been unreliable. download_data.py defaults to
# --source auto: try Stanford, then fall back to WILDS (pip install wilds; CodaLab-hosted mirror
# of the same dataset). Other options if that's also down:
#   python -m repl.download_data --source wilds                              # skip Stanford entirely
#   python -m repl.download_data --waterbirds-url <academic-torrents-or-hf-mirror-url>
# Academic Torrents mirrors the exact tarball (waterbird_complete95_forest2water2.tar.gz, ~490 MB)
# but needs a BitTorrent client to fetch, not a plain URL -- download it there manually, then
# either point --waterbirds-url at wherever you re-host the file, or just extract it straight into
# <data>/waterbird_complete95_forest2water2/ yourself. Any mirror's metadata.csv is checked for the
# img_id/img_filename/y/split/place columns prepare_waterbirds.py expects before it's trusted.

# 1) smoke test: 20 questions per run, checks chat template / parsing end to end (~5 min)
python -m repl.run_replication --models qwen3 --scale pilot --extra --limit 20
#    -> open reports/pilot/*/report.md and read a few raw answers in results/

# 2) pilot for the midway: 1,000 Waterbirds (250/group) + 450 originals + 3,600 typographic
rm -rf results/pilot reports/pilot
python -m repl.run_replication --models qwen3 --scale pilot

# 3) full replication (all four models if compute allows)
sbatch repl/run_replication.py --models qwen3 glm intern onevision --scale full
```

Runs are resumable; rerunning skips finished rows.

## Protocol decisions (and why)

* **Prompts**: imported verbatim from the authors' `inference/prompts.py` (Appendix B.4).
* **Decoding**: greedy for both base and strategy. The authors' README runs the strategy prompt with
  `--greedy`; the paper doesn't state the base setting for Table 10, so we use greedy for both to keep
  the comparison controlled. The 5-sample T=0.7 setting is available (drop `--greedy`).
* **Max new tokens**: 2048 (the default in the authors' `run_perception.py`). `report.md` logs the
  truncation rate; if it's above ~2%, rerun with `EXTRA="--max-tokens 4096"`.
* **Waterbirds split = all 11,788 images.** The paper doesn't say. Back-solving Table 10
  (overall = (1−f)·aligned + f·conflicting) gives f ≈ 0.31 for all four models. That matches the
  full dataset (f = 0.317), not test (0.50) or train (0.05). The pilot is stratified (f = 0.50), so
  `report.md` adds an "Overall (reweighted to full mix)" row that can be compared with the paper.
* **Aligned / conflicting**: landbird on land and waterbird on water are aligned; the other two are
  conflicting (authors' `score_waterbirds.py`).
* **Reasoning length**: number of generated tokens under the model's own tokenizer (vLLM's count).
  The authors re-tokenize the decoded text, which matches up to special tokens.
* **vLLM instead of HF `generate`**: about 20–50× faster. Greedy outputs can differ slightly from HF
  because of kernel numerics. State this as a known source of deviation.
* **GLM answer parsing**: GLM puts its answer in `<|begin_of_box|>…<|end_of_box|>`. The authors'
  perception scorer has no fallback when those markers are missing (their Waterbirds scorer does).
  We keep special tokens when decoding GLM, and fall back to `<answer>` tags only if no box is found.
  The fallback rate is in `report.md`.

## Rough compute (estimates; replace with measured times)

Greedy, about 300–700 output tokens per answer (Table 10 lengths), 8–9B models in bf16 on one GPU.

| Run (per model, base + strategy) | Generations | A100-80GB (est.) | A6000 (est.) |
|---|---|---|---|
| Pilot (1,000 WB + 4,050 perception) | ~10k | ~0.5–1 h | ~1–2 h |
| Full Waterbirds (11,788) | ~23.6k | ~1–2 h | ~2–4 h |
| Full typographic (32,400) + original (4,050) | ~73k | ~4–6 h | ~8–12 h |

Visual distractors via Gemini (optional): 48,600 edits for the full set. That's roughly $1–2k at
current image-edit pricing; check current pricing before relying on that figure. A subset (for
example N=4 conflicting, 50 per class = 450 edits) costs on the order of $20.

## Verification done so far (no GPU)

* Prep on the real ImageNet-9 download: 4,050 originals (matches paper), 8 overlays per image,
  every image path in the question files exists. Overlay output inspected visually.
* Waterbirds prep on a synthetic `metadata.csv` with the real group counts: 11,788 rows, f = 0.317.
* Scorer on synthetic outputs in each model's real answer format (Qwen `<answer>`, GLM box,
  OneVision `Answer: X`, a truncated trace): accuracy, groups, CIs, McNemar p, and the reweighted
  overall all match hand computation. This test caught two bugs (GLM parsing with stripped box
  tokens; relative paths in the overlay subprocess), both fixed.
* **Not yet verified:** `run_vllm.py` against real models; there was no GPU in the build environment.
  Run the step-1 smoke test and read some raw outputs before trusting the numbers.
