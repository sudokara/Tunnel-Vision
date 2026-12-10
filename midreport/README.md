# Midpoint experiment artifacts

The newer [clean-SFT validation plots](clean8b_v1/README.md) are in
`midreport/clean8b_v1/`, including the applied human adjudications. The figures
below describe the earlier frozen-model prompt comparison.

Generated from `results/delta_a100_interactive_timing80` (standard) and
`results/delta_a100_idis_r1` (literal Idis guidance). The 8-question timing run is
not pooled with the baseline. No inference, judging, or source-result edits occur.

## What to include

- `robustness_partial.png`: partially populated four-panel figure for distractor count and evidence position.
- `main_results.tex`: main comparison with paired 95% document-bootstrap intervals.
- `paired_reasoning_length.png`: paired token plot (recommended companion).
- `correctness_transitions.png` / `.tex`: paired correctness outcomes (choose one).
- `results_by_modality.png` / `modality_results.tex`: exploratory subgroup results.
- `reasoning_length_distribution.png`: alternative to the paired token plot.
- `run_coverage.tex`: execution coverage and exclusions; disclose these in the report.
- `runtime_reliability.tex`: measured generation cost on 65 matching generated pairs.
- `qualitative_examples.tex` / `.json`: selected examples and complete original texts.
- `experiment_configuration.tex`: shared configuration.
- `figures.tex`: figure includes with captions, using paths relative to repository root.

For a short report, use the main table, the partial robustness figure, and one
reasoning plot; incorporate the coverage counts in the surrounding prose. The
remaining artifacts are alternatives, not a recommendation to include all of them.

## Cohort and interpretation

Both manifests contain 100 identical planned questions. The baseline saved 80
generated responses. The guided run saved 100 attempts: 66 generated responses
and 34 FileNotFoundError records for missing gold-page images. Of the 80 matching
saved IDs, 15 have a guided missing-image failure, leaving 65 generated pairs.
Seven of those pairs have at least one judgment awaiting review. All main quality
tables and plots therefore use the same 58 fully scored pairs from 55 source
documents. One response per question; no best-of selection. The runtime table uses
all 65 generated pairs because semantic review does not affect timing.

No pending judgments were automatically adjudicated. No missing-image error was
converted into a semantic failure for the prompt comparison. Source fingerprints,
judgment prediction hashes, shared claims, judge configuration, decoding settings,
seeds, and paired visual-token counts are checked before generating outputs.

This is a post-execution, complete-case comparison, not a result on all 100 planned
questions. Missing files and incomplete execution can change the subset's
composition. Review-pending responses require human adjudication before use in
semantic metrics. Evidence F1 is citation page-set overlap in gold-only inputs,
not retrieval performance or claim-level grounding. Reference-based LLM judging
does not independently verify claims against page images.

Correctness: 32.8% without guidance versus
25.9% with guidance (-6.9
percentage points). Completeness: 57.1% versus
52.4%. Mean reasoning tokens:
994.7 versus 982.3.
There are 1 incorrect-to-correct transitions and
5 correct-to-incorrect transitions. Inspect intervals in
the main table before drawing conclusions; these small-sample results do not
establish a general effect of guidance. Only the zero-distractor condition has
been measured. Planned training curves have no fabricated data.

## Reproduce

From the repository root, with NumPy and Matplotlib installed:

```bash
python3 -m pip install -r midreport/requirements-report.txt
python3 midreport/generate.py
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=midreport midreport/tables_preview.tex
```

Bootstrap: 5,000 source-document cluster resamples, seed 42;
same resample used for both conditions, question-weighted means. CIs reflect
resampling of this observed subset, not judge uncertainty, decoding randomness,
missing-data uncertainty, or generalization guarantees. Subgroup intervals are
exploratory and not adjusted for multiple comparisons.

Each individual table is an input fragment. Use `booktabs`, `graphicx`, and `array`
in the report preamble and `\input{midreport/main_results.tex}` from the repository
root. `tables_preview.tex` renders every table on a separate page for inspection.
`analysis.json` records statistics, settings and input SHA-256 hashes;
`paired_metrics.csv` identifies the exact analyzed pairs;
`excluded_questions.csv` records why each remaining question was excluded.
