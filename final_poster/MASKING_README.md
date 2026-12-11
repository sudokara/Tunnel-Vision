# Final poster: page-masking figure

    Generated from four independently saved runs (frozen, clean-SFT, distractor-SFT,
    distractor-SFT + DPO), each run across 5 masking variants (original, sham no-op,
    mask-distractors, mask-random-irrelevant-page, mask-gold-page) on the same
    32-question panel. No inference, judging, or source-result edits occur in this
    script.

    ## Outputs

    - `figure6_masking.png`: correctness vs. masking intervention, one series per
      condition, 95% source-document bootstrap intervals. The mask-gold-page column
      is highlighted.
    - `masking_run_coverage.csv`: saved/valid/judged counts per condition.
    - `masking_analysis.json`: full per-condition/variant bootstrap stats for
      reproducibility.

    ## Reproduce

    ```bash
    python3 final_poster/generate_figure6_masking.py \
      --frozen-dir RUN_DIR --clean-sft-dir RUN_DIR \
      --distractor-sft-dir RUN_DIR --distractor-sft-dpo-dir RUN_DIR
    ```
