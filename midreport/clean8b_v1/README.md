# Clean-SFT validation plots

These figures use `downloads/clean8b_v1/clean8b_v1/inference/val_q16_r1_t8192`:
16 validation questions, one response in each of three contexts (48 responses),
including seven applied human adjudications. The noisy contexts add two random
or two nearby pages, with the gold evidence block in the middle.

| Figure | Contents |
| --- | --- |
| `performance_by_context.png` | Fully correct answers, claim completeness, and evidence F1. |
| `evidence_selection.png` | Gold-page precision/recall and the rate of citing any added page. |
| `question_completeness.png` | Claim coverage for all question/context pairs; crosses mark answers that are not fully correct, H marks human decisions, and gray marks unresolved answers. |
| `paired_reasoning_length.png` | Clean versus noisy reasoning tokens for the same questions; both axes use log scales when all lengths are positive. |

Recreate from the repository root:

```bash
python3 -m pip install -r midreport/requirements-report.txt
python3 midreport/clean8b_v1/generate.py
```

The script refreshes the run's derived summaries using the existing summarizer.
It does not invoke a model or change predictions, machine judgments, or human
labels. Optional `--run-dir` and `--out-dir` flags select other copies of this
evaluation panel. Both the three-condition validation and nine-condition test
panels are supported; the latter shows all nine conditions in the performance,
evidence, and completeness figures. Paired reasoning plots compare clean against
random-2-middle and nearby-2-middle. Test figures are labeled "Test subset".
Use `--label "Distractor SFT"` for a distractor-trained adapter, with
`--out-dir midreport/distractor8b_v1` to keep its plots separate. `analysis.json` records source hashes, exact question IDs, sample
counts, human decisions, per-question metrics, and plotted estimates.

Performance-panel whiskers are 95% source-document cluster-bootstrap intervals
(5,000 resamples, seed 42). Correctness and completeness use the same fully scored
questions across all three conditions; evidence and reasoning use all completed
questions. Reasoning pairs without parsed reasoning boundaries are omitted and
their matched counts are shown; their answer scores remain in quality metrics.
Pending reviews are excluded jointly from semantic comparisons and
shown in gray in the heatmap. Intervals describe this small observed validation
sample, without accounting for judge error or decoding variability.

These are development-set results for the checkpoint selected on validation loss,
not final test results or a comparison with the frozen/distractor-SFT models.
Citation scores measure overlap with annotated page sets, not claim-level visual
faithfulness. A cross can indicate an omission rather than a factual error.
Source evidence pages are always present, so high clean citation scores are a weak
selection test. Counts and gold positions beyond this panel have not been evaluated.
