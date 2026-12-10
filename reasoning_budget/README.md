# Controlled reasoning-budget experiment

Run from the repository root. Use the [fresh-workspace setup and adapter-copy
instructions](../page_masking/README.md) first. Keep both new folders in the
checkout: the Modal image, Volume and dataset preparation are shared.

If the workspace has not been prepared yet, run this once and wait for it:

```bash
modal run reasoning_budget/run_modal.py --stage prepare
```

This is the same CPU-only preparation used for masking: pinned QA metadata,
the original frozen 32-question test panel, and its 217 images. There is no
dataset ZIP or cross-workspace dependency. If masking preparation completed
already in this workspace/Volume, skip this step. GPU runs reuse stored data.

## What is controlled

Each question/page context is evaluated at thinking-generation caps of
**512, 2,048 and 8,192 tokens**, followed by a **separate 1,024-token answer
allowance**. All budgets use the same questions, ordered pages, prompt,
temperature 0.7, top-p 0.95 and matched reasoning seeds. The answer phase is
independently reseeded with `response_seed + 1`, identically across budgets.

1. Generate reasoning until `</think>`, EOS, or the selected thinking cap.
2. If the model did not close its thinking block, insert `</think>` explicitly.
   Append the same two-newline separator in all conditions.
3. Continue from that reasoning prefix with the same images and an independent,
   fixed answer-generation allowance. The answer can stop early at EOS.

This is a two-phase intervention, **not** simply reducing total output length.
Every budget, including 8,192, uses the same handoff procedure. It requires a
Thinking model whose chat template opens `<think>`; the runner fails clearly if
that format is absent. It does not silently adapt an Instruct model's prompt.
The default 8,192-thinking + 1,024-answer condition differs from the poster's
8,192-total-output run. Compare budgets within these new runs, not as a direct
replacement for the old measurements.

If reasoning finishes before the cap, that cap is not binding: budgets measure
maximum allowed thinking, not a requirement to generate exactly that many tokens.
The cap includes any naturally generated thinking delimiter. Always report
actual reasoning length and the fraction that exhaust their thinking allowance.

## Smoke test

```bash
modal run --detach reasoning_budget/run_modal.py --stage run \
  --name smoke_budget_base --questions 1 --conditions nearby_2_middle \
  --budgets 32,64 --answer-tokens 128
```

Check `predictions.jsonl` for `status: ok`, two different `reasoning_budget`
values, the same `answer_budget`, and an answer phase even when
`reasoning_budget_exhausted` is true. Short smoke limits can produce malformed
or incomplete final answers; those are not inference errors. Inspect the log
for GPU loading, and check `attempts.jsonl` for hardware and library versions.

## Full background runs

```bash
modal run --detach reasoning_budget/run_modal.py --stage run --name budget_base16 --questions 16
modal run --detach reasoning_budget/run_modal.py --stage run --name budget_clean16 --questions 16 --adapter adapters/clean
modal run --detach reasoning_budget/run_modal.py --stage run --name budget_distractor16 --questions 16 --adapter adapters/distractor
modal run --detach reasoning_budget/run_modal.py --stage run --name budget_dpo16 --questions 16 --adapter adapters/dpo
```

Each call requests one GPU; separate calls can run concurrently if the workspace
permits. They remain running after your local terminal disconnects. No judging
is invoked. Models are loaded once per run and reused across all budgets.

Defaults: 16 unique questions; `clean,random_2_middle,nearby_2_middle`; three
thinking caps; one response. That is **144 responses per model**. `--questions 32`
uses the entire frozen panel and yields 288 responses. The chosen subset is a
fixed prefix of the existing test panel, not a selection based on failures.
Increase `--responses` to repeat every condition under paired sampling seeds.

Example configurable run:

```bash
modal run --detach reasoning_budget/run_modal.py --stage run \
  --name budget_distractor32_r3 --adapter adapters/distractor \
  --questions 32 --responses 3 --budgets 512,2048,8192 --answer-tokens 1024 \
  --model Qwen/Qwen3-VL-8B-Thinking --precision bf16 \
  --context-tokens 32768 --image-tokens 1024
```

Keep budgets, question count, conditions and decoding settings equal between
models. `--model` can change, but adapters must match that base model and the
model must support the required Thinking format. The default GPU is A100 80GB,
configurable with `TV_MODAL_GPU`. There is no quantization or CPU offload.

## Outputs and resume

Persistent Volume: `tunnel-vision-interpretability` (or `TV_MODAL_VOLUME`).
Results: `/runs/reasoning_budget/<name>/`. Models/adapters/images use the shared
paths documented in the masking README. Inference creates no new model weights.
The run includes standard `run.json`, `manifest.jsonl`, `predictions.jsonl`,
`attempts.jsonl`, unjudged summaries and logs. Each budget has its own example
and variant identifiers, so judging and summaries cannot overwrite other caps.

Extra prediction fields include:

- `reasoning_budget`, `answer_budget`, actual `reasoning_tokens` and
  `final_output_tokens`.
- `reasoning_phase_stop`, `reasoning_boundary_forced`,
  `reasoning_budget_exhausted` and `answer_budget_exhausted`.
- Separate sampled reasoning/answer token IDs and `inserted_token_ids`.
- `total_output_tokens`: sampled non-EOS tokens only; inserted handoff tokens
  are excluded. `total_sampled_tokens` additionally includes sampled EOS tokens.
- `generated_token_ids` / `raw_output`: the assembled continuation, including
  inserted handoff tokens, so parsing and replay retain the exact boundary.
- Answer-phase seed and input length, end-to-end generation time and peak GPU
  memory. Two full prefills are used; runtime cost should be measured directly.

The context check reserves room for the longest thinking cap plus the answer
allowance and 64 handoff-token slots; these extra slots are not model output.
The actual second-phase length is checked again before generation. No pages or
targets are truncated to fit.

Rerun an identical command/name to resume completed responses, or add
`--retry-failed` for recorded errors. Use a new name after changing settings,
code, or an adapter. Do not concurrently write the same name. GPU invocations
have a 24-hour limit; finished responses persist if a run is interrupted.

## Download and judge locally

```bash
mkdir -p downloads/interventions
modal volume get tunnel-vision-interpretability /runs/reasoning_budget/budget_distractor16 downloads/interventions/budget_distractor16

python3 -m tunnel_vision.judge \
  --run-dir downloads/interventions/budget_distractor16 \
  --backend codex --judge-model gpt-6.1-sol \
  --claims-cache testing/reference_claims.jsonl --batch-size 5
python3 -m tunnel_vision.summarize --run-dir downloads/interventions/budget_distractor16
```

Use the existing local Codex environment. Follow the masking README's image
download, HTML review and adjudication commands, replacing the run directory.
No preference data is created by these judgments. Until ambiguous cases are
resolved, semantic metrics can remain null. Valid generations with missing
answers score zero; infrastructure errors remain unscored and should be retried.

Intended plots: correctness/completeness versus **assigned cap**, actual token
length and wall time versus cap, and thinking/answer-exhaustion rates. Pair
differences within question/context/seed, average repeats before document
bootstrap comparisons, and show failures rather than filtering them away.
The controlled cap plus forced handoff is the intervention; it does not prove
that naturally shorter reasoning causes higher accuracy.

Reference: [Transformers stopping criteria](https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.StoppingCriteria).
