# Final poster: Figure 4 and DPO error categories

    Generated from four independently saved runs (frozen, clean-SFT, distractor-SFT,
    distractor-SFT + DPO) on the same held-out question set. No inference, judging,
    or source-result edits occur in this script.

    ## Before this will show real correctness panels

    Each condition needs a judged `judgments.jsonl` (via `tunnel_vision.judge`) in its
    run directory. Until then, `figure4.png`'s correctness row reads "Awaiting judge
    results" rather than fabricating points — evidence F1 does not need the judge and
    is always populated from `predictions.jsonl` alone.

    ## Outputs

    - `figure4.png`: 2x2 panel, correctness/evidence F1 vs. distractor count/gold position,
      one series per condition, 95% source-document bootstrap intervals.
    - `dpo_error_categories.csv`: Section 5.5 breakdown (correct w/ exact gold citations,
      correct w/ extra citations, wrong despite gold citations, wrong + distractor-driven)
      for distractor-SFT vs. distractor-SFT+DPO.
    - `run_coverage.csv`: planned/saved/valid/judged counts per condition.
    - `analysis.json`: full config, bootstrap settings, and per-condition paths for reproducibility.

    ## Reproduce

    ```bash
    python3 -m pip install -r midreport/requirements-report.txt
    python3 final_poster/generate_figure4.py \
      --frozen-dir RUN_DIR --clean-sft-dir RUN_DIR \
      --distractor-sft-dir RUN_DIR --distractor-sft-dpo-dir RUN_DIR
    ```

    All four run directories must share the exact same planned question set and
    decoding settings (model, precision, token budgets, temperature/top-p, prompt
    variant) — the script asserts this rather than silently comparing mismatched runs.
