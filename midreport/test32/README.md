# Test-set evaluation and human review

Local evaluations are in `downloads/test32/<model>/test_q32_r1_t8192/`, where
`<model>` is `base8b_v1`, `clean8b_v1`, or `distractor8b_v1`.
Each contains the same 32 questions and nine context variants (288 responses).

Each evaluation's `human_review.html` displays unresolved judge cases and source
pages. Exports are named `human_review_<model>_test_q32_r1_t8192.jsonl`.
After downloading your completed reviews, run from the repository root:

```bash
bash scripts/finalize_test_reviews.sh
```

Pass a directory as its first argument if your browser saves reviews elsewhere:

```bash
bash scripts/finalize_test_reviews.sh /path/to/review-downloads
```

The script applies all available exports before it checks
whether those decisions can resolve identical cases elsewhere. Reuse requires
an exact question, reference, answer, ordered checklist, and supplied page set;
it never assumes a verdict transfers merely because the question repeats.
Conflicting decisions stay pending. Histories include applied validation and
test reviews, with matching prediction hashes. The 32 test questions are disjoint
from the earlier 16-question validation panel, so validation reviews do not
automatically resolve these new questions.

The plotting command generates four PNGs and `analysis.json` per model. Quality
plots use the same fully scored questions across all nine conditions. Pending
reviews remain gray in the heatmap; the source machine labels are preserved.
Budget-exhausted responses without a final answer score zero for answer quality.
If their reasoning boundary is missing, they are omitted only from paired
reasoning-length plots, which show their own matched sample counts.
The page list updates after adjudication, so it may be empty. Drafts for a page
whose queue changes have a different browser-storage key; export before refreshing.

## Completed comparison

All 32 questions now have scores in every context for all three models (864
responses total). Human decisions applied: base 11, clean SFT 25, distractor
SFT 24. The two supplementary distractor decisions both mark the PBCV-1 response
incorrect, with one of four reference claims covered. They are preserved in
the run's `human_judgments.jsonl` alongside the original 22 decisions.

The finalization script also regenerates the shared report in this folder:

- `model_comparison.png`: clean versus the average of eight noisy contexts.
- `performance_by_context.png`: all three models side by side in each of the nine
  contexts, with correctness, completeness, and evidence F1 in separate panels.
- `main_results.tex`: correctness, completeness, and evidence F1 for each model.
- `condition_results.tex`: correctness and evidence F1 for all nine contexts.
- `paired_differences.tex`: paired changes and 95% source-document bootstrap intervals.
- `comparison.json`: full numeric results and input-label fingerprints.
- `insights.txt`: interpretation and limitations of the full 32-question comparison.

The tables require LaTeX packages `booktabs`, `graphicx`, and `array`. Noisy
averages first average the eight contexts within each question, then average
questions. The tested grid is not a balanced full factorial. The shared report
refuses to run if any semantic scores are unresolved or the manifests differ.
Regenerate just the shared comparison with:

```bash
python3 midreport/test32/compare.py
```

Browser exports with a suffix such as `(1)` are supplementary files; apply them
explicitly before finalizing. For the two additional decisions applied here:

```bash
python3 -m tunnel_vision.adjudicate \
  --run-dir downloads/test32/distractor8b_v1/test_q32_r1_t8192 \
  --audit-file "$HOME/Downloads/human_review_distractor8b_v1_test_q32_r1_t8192(1).jsonl"
bash scripts/finalize_test_reviews.sh
```

The unsuffixed exports and this particular supplement cover disjoint responses,
so replaying them preserves all decisions. If a newer export changes an earlier
decision, replace the older export before rerunning finalization to avoid
reapplying its old label.

## Which SFT comparisons belong in the report?

The [proposal](../../docs/Proposal.pdf), Section 5, and
[midreport](../../docs/midreport.pdf), Sections 5.4-5.5, commit to testing
clean-to-noisy degradation, preservation of clean performance, distractor count,
type and position, reasoning length, and answer-versus-citation failures.
The handwritten answers in [grecaptcha](../../docs/grecaptcha.pdf) add three
important controls: question-level averaging (Q1), clean SFT as the task-training
control with matched example/optimizer budgets and document-disjoint splits
(Q3), and a future within-question reasoning-budget intervention (Q4).

Five focused figures are in `sft_comparison/`. All use the same 32 test questions,
the existing adjudicated labels, and the original generation settings. The
first three are the strongest choices for the main report; the other two provide
diagnostics rather than independent evidence of a causal mechanism.

| Figure | Comparison and purpose |
| --- | --- |
| [sft_effects.png](sft_comparison/sft_effects.png) | Primary benefit/drawback plot: distractor SFT minus clean SFT on clean inputs, matched noisy inputs, and the reduction in clean-to-noisy degradation. Shows correctness, completeness, evidence F1, and paired uncertainty. A smaller degradation can arise partly from worse clean performance, so show all three effects together. |
| [sft_robustness_ablations.png](sft_comparison/sft_robustness_ablations.png) | Tests the proposed count, type and position hypotheses without mixing them: count 0/1/2/4 for random pages with gold first; random versus nearby with two pages averaged equally over three positions; position at two pages separately for random and nearby. |
| [sft_evidence_behavior.png](sft_comparison/sft_evidence_behavior.png) | Separates precision, recall, exact page-set matching and added-page citations. Joint answer/citation outcomes show whether citation improvements translate into correct answers, including wrong answers that cite gold pages. These are citation associations, not proof the answer relied on a particular page. |
| [sft_answer_transitions.png](sft_comparison/sft_answer_transitions.png) | Shows clean-to-noisy correctness flips within each model and helped/harmed responses on identical noisy inputs. The final panel tests retention on the same subset that both models solve cleanly, avoiding different starting populations. This measures correctness stability, not semantic equivalence of answer wording. |
| [sft_output_cost.png](sft_comparison/sft_output_cost.png) | Compares parsed reasoning length, all generated tokens and budget exhaustion. Shared valid pairs are used only for parsed reasoning; total-output and exhaustion metrics retain all failures. Token counts do not measure total GPU cost or demonstrate that shorter reasoning causes better answers. |

Keep the existing [three-model overview](model_comparison.png) alongside these:
base-to-clean-SFT estimates the general task-training change; clean-SFT-to-
distractor-SFT estimates the incremental change associated with distractor
training under the matched setup. Evidence F1 is computed per question, not
from pooled pages. Noisy contexts are averaged within question before averaging
questions; bootstrap intervals resample source documents, preserving paired
model/context observations. These are exploratory comparisons without a
multiple-comparison correction or variation across training seeds.

### Verified training controls and their limits

`sft_comparison/training_controls.json` records a check of the actual saved
training inputs/configurations: both runs use the same 800 questions, 3,200
examples, 400 optimizer steps, rank 16, learning rate 2e-5, accumulation 8,
one epoch, seed 42, model revision and validation set. Clean SFT repeats every
clean question four times. Distractor SFT uses one clean and three noisy
contexts per question. Train/validation/test question and canonical document
sets, including supplied donor documents, have no overlap in these manifests.

This matches examples and optimization budgets, not input tokens or GPU hours.
Both runs select checkpoints using the same validation-loss rule; the selected
clean adapter is checkpoint 175 and the distractor adapter is checkpoint 400.
Thus the evaluated checkpoints have different update counts even though both
training runs were allocated and completed 400 steps. A stricter fixed-update
sensitivity check would additionally evaluate clean checkpoint 400 on this
same test manifest. The current runs use final-answer/citation targets, not the
STaR-filtered reasoning targets discussed as a planned method in the PDFs.

### Current interpretation and work still needed

On this panel, noisy evidence F1 rises from 75.3% to 91.0%; added-page citation
falls from 56.6% to 15.2%. Precision rises from 67.0% to 91.8%, with a recall
tradeoff from 97.7% to 94.7%. Noisy correctness rises only 2.34 percentage
points and completeness 0.65 points; their paired 95% intervals include zero.
Clean correctness falls by one question and clean evidence F1 falls 6.61 points.

The 11 questions both models answer correctly when clean retain correctness on
84.1% of their noisy variants for either model. The transition plot therefore
does not support claiming that distractor SFT better preserves already-correct
answers in this subset, despite its smaller aggregate clean-to-noisy gap.
That gap also reflects clean performance and noisy improvements on questions
the model initially answered incorrectly. Nearby-middle remains the weakest
evidence-selection position for distractor SFT; answer accuracy does not show
a consistent monotonic count decline or universal middle-position penalty.

Treat completeness differences cautiously: the prior response audit found
inconsistent claim-coverage labels for nearly identical answers. Existing
labels are preserved here; bootstrap intervals do not capture judge error.
Cross-model, side-by-side review of differing claim labels is still useful.

Q4 requires new inference, not another correlation plot: vary the reasoning
budget for the same questions, page sets and orders with fixed decoding
settings, then compare correctness and added-page citations. Implement the
promised final-answer fallback/reserve when reasoning exhausts its budget;
report exhaustion and missing-answer rates and retain every outcome. The
current 8,192-token cap covers the entire generated output and is not a
separate reasoning budget. The output-cost figure is descriptive and does not
complete that causal experiment. The current grid also supports nearby counts
only at two pages; broader count/type combinations need additional runs.

Regenerate these five figures and their numeric `analysis.json` without any
model or judge calls:

```bash
python3 midreport/test32/sft_analysis.py
```

`scripts/finalize_test_reviews.sh` also runs this command after applying reviews
and rebuilding the existing plots/tables. It leaves the recorded training-control
audit unchanged because that audit describes the saved training runs.

## Page-order analysis using existing responses

`page_order/` analyzes 576 saved responses: the same 32 questions, three models,
two distractor types and three gold-block positions, always with exactly two
added pages. It uses no new generation, GPU, Modal, or judge calls. Before
comparing, the script verifies identical page identities/image paths and
question/reference fields, fixed relative ordering of the two distractors,
matched sampling seeds across positions, and matching inference configurations
apart from adapters. The existing applied human labels remain unchanged.

| Output | Purpose |
| --- | --- |
| [paired_position_effects.png](page_order/paired_position_effects.png) | Within-question middle minus average(first, last) effects on correctness, completeness and evidence F1, with 95% paired document-bootstrap intervals. Negative values indicate a middle-position penalty. |
| [order_sensitivity.png](page_order/order_sensitivity.png) | Questions correct in every order, wrong in every order, or changing correctness; plus the fraction whose cited page set changes. Identical aggregate scores can hide different questions succeeding. |
| [page_citations_by_order.png](page_order/page_citations_by_order.png) | Citation rates for gold pages and each fixed distractor identity as the gold block moves. These are output citations, not attention weights. |
| `middle_minus_edges.tex`, `last_minus_first.tex` | Report tables with paired contrasts and intervals, including added-page citation changes. Positive added-page citation changes indicate more over-selection of annotated non-gold pages. |
| [insights.txt](page_order/insights.txt), `analysis.json` | Interpretation, uncertainty, numeric results and source fingerprints. |
| `changed_questions.jsonl` | 89 model/type/question cases with changed correctness or citation sets, including 38 with correctness flips. Each contains the reference, all three generated answers, scores, supplied-image paths and citations for comparison. This is a diagnostic case list, not a new human-review queue. |

The clearest position effect is distractor SFT with nearby pages: evidence F1
is 85.0% / 75.0% / 86.8% for gold first / middle / last. The middle-versus-edge
effect is -10.91 points (95% interval -16.49 to -5.79). Added-page citation rises
to 59.4% in the middle versus 31.3% and 25.0% at the edges: +31.25 points
relative to the average edge rate (interval +17.19 to +45.31). Gold pages are
still cited in every nearby-middle response; the problem is extra citations.
The distractor model still exceeds clean SFT's evidence F1 at every position.

For random pages, distractor SFT cites no added pages across these three orders
and changes its cited page set on only 2/32 questions, versus 15/32 for clean
SFT. In contrast, nearby citation sets change on 19/32 distractor-SFT questions
versus 10/32 for clean SFT. Clean SFT's near-universal nearby-page citations
make its low scores less sensitive to position; stability alone is not success.

Answer-quality effects are less conclusive: every model/type correctness and
completeness middle-versus-edge interval includes zero. Clean SFT's random
accuracy is 40.6% at every position, yet 6/32 questions change correctness.
There is no established universal middle-position answer penalty on this panel.
These are single-response paired comparisons; the document bootstrap does not
capture grading uncertainty or variation across generation/training seeds.
The script found no conflicting semantic scores for exactly identical answer
strings across these orders, but this does not validate paraphrases or the rubric.

Regenerate locally (also included in `scripts/finalize_test_reviews.sh`):

```bash
python3 midreport/test32/page_order.py
```
