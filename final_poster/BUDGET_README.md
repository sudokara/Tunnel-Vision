# Final poster: reasoning-budget figure

    Generated from four independently saved runs (frozen, clean-SFT, distractor-SFT,
    distractor-SFT + DPO), each run across reasoning budgets 512/2048/8192 tokens on
    the same 16-question panel (clean / random-2-middle / nearby-2-middle context
    variants). No inference, judging, or source-result edits occur in this script.

    ## Outputs

    - `figure5_budget.png`: correctness and completeness vs. reasoning token budget,
      one series per condition, 95% source-document bootstrap intervals.
    - `budget_run_coverage.csv`: saved/valid/judged counts per condition.
    - `budget_analysis.json`: full per-condition/budget bootstrap stats for reproducibility.

    ## Reproduce

    ```bash
    python3 final_poster/generate_figure5_budget.py \
      --frozen-dir RUN_DIR --clean-sft-dir RUN_DIR \
      --distractor-sft-dir RUN_DIR --distractor-sft-dpo-dir RUN_DIR
    ```
