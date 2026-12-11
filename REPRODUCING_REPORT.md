# Reproduce the report figures

Run these commands from the repository root. Install NumPy, Matplotlib, and
pdfplumber for the plots. Use the project's judge and training requirements
for those stages. The saved predictions, judgments, test manifest, baseline
summaries, and checkpoints are separate inputs.

Set `TUNNEL_VISION_PROJECT` to the directory containing the saved `outputs/`
tree and `TUNNEL_VISION_INPUTS` to the directory containing the original
evaluation exports. The scripts default to the repository root and Downloads,
respectively. Run against a copy because the scripts write their outputs to
these locations.

| Script | Saved inputs |
| --- | --- |
| `scripts/document_guided/plot_results.py` | `outputs/document_guided_evaluation/{manifest,response_metrics,judgments}.jsonl` |
| `scripts/document_guided/plot_matched_comparison.py` | Guided inputs above, `testing/{test_manifest,reference_claims}.jsonl`, `response_metrics*.jsonl` for the three baselines, and `outputs/modal_dpo_test32_judged/dpo/adjudicated/response_metrics.jsonl` |
| `scripts/poster_dpo/plot_poster.py` | `poster_pages.pdf`, SFT baseline response metrics and the adjudicated DPO run |
| `scripts/poster_dpo/plot_reasoning_order.py` | Three baseline response metrics and prediction exports, and the adjudicated DPO run |
| `scripts/plot_noisy_pilot.py RESULTS_DIR` | `results.jsonl`, `reference_judgments.jsonl`, and `visual_judgments.jsonl` in the supplied directory |
| `midreport/plot_robustness.py --paired-csv PATH --noisy-csv PATH --output PATH` | Saved clean paired metrics and noisy pilot metrics CSVs |

Run each script with `python`. The matched guidance comparison uses the
same 288 contexts as the baseline, counts empty outputs as zero, and retains
provisional judgments. Original whiskers in that plot were digitized from
the slide.

## Guided answer scoring

To rebuild the scored run from saved inference, place the source export at
`$TUNNEL_VISION_INPUTS/document_guided_results`. With the repo on the import
path, run:

```sh
PYTHONPATH=. python scripts/document_guided/prepare.py
PYTHONPATH=. python scripts/document_guided/judge.py
PYTHONPATH=. python scripts/document_guided/score.py
```

The judge invokes the authenticated Codex CLI. Use saved judgments to reproduce
the reported scores exactly.

## DPO

Use the repository training entry point with the starting SFT adapter for
the run you are reproducing and the approved train/validation exports:

```sh
python -m tunnel_vision.train --mode dpo --adapter "$SFT_ADAPTER" \
  --train-file "$DPO_TRAIN" --eval-file "$DPO_VAL" --data-root "$IMAGE_ROOT" \
  --output-dir "$DPO_OUT" --epochs 1 --learning-rate 5e-6 --beta 0.1 \
  --gradient-accumulation-steps 8 --precision bf16 \
  --max-context-tokens 32768 --max-image-tokens 1024
```

The exporter and trainer accept `preference_target: 0.5` for ties and
`1.0` for strict preferences. Older data with no target uses a strict
preference. For matched inference use `tunnel_vision.infer` with the frozen
test manifest, one response per context, and the saved decoding settings.
