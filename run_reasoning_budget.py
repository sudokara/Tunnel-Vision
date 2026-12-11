"""Reasoning-budget inference harness: mirrors tunnel_vision.infer.run() exactly,
except the generation step is the two-phase bounded-thinking/answer logic from
reasoning_budget_generate.py. Built because the teammate's version (which plugs a
pluggable generator into a modified tunnel_vision.infer.run) depends on files
(run_on_modal.py, a refactored infer.py) that don't exist in this checkout.
Output schema matches normal tunnel_vision.infer runs (final_answer,
predicted_page_ids, reasoning_tokens, etc. via the same decode_generation/parse_final),
plus extra reasoning_budget-specific fields, so tunnel_vision.summarize/judge work unchanged.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

from tunnel_vision.common import append_jsonl, digest, example_id, exclusive_lock, read_jsonl, write_jsonl
from tunnel_vision.infer import init_run, response_seed, run_config
from tunnel_vision.parsing import decode_generation
from tunnel_vision.runtime import encode, environment, load_model, load_rows, model_arguments, resolve_model

from reasoning_budget_generate import budget_rows, generate, parse_budgets


def run(args):
    base_rows = load_rows(args.manifest, "test")
    budgets = parse_budgets(args.budgets)
    resolve_model(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".inference.lock"):
        expanded_path = output / "inputs/budgets.jsonl"
        expanded_path.parent.mkdir(parents=True, exist_ok=True)
        rows = budget_rows(base_rows, budgets)
        if expanded_path.exists() and read_jsonl(expanded_path) != rows:
            raise ValueError("Budget inputs changed; use a new output directory")
        write_jsonl(expanded_path, rows)

        meta = init_run(output, run_config(args, rows), rows)
        result_file = output / "predictions.jsonl"
        existing = read_jsonl(result_file, repair_tail=True)
        latest = {(example_id(r), r["sample_id"]): r for r in existing}
        expected = {(example_id(r), s) for r in rows for s in range(args.responses)}
        if set(latest) - expected:
            raise ValueError("Predictions contain unexpected question/response identifiers")
        if any(r["run_fingerprint"] != meta["run_fingerprint"] for r in existing):
            raise ValueError("Predictions belong to another run")

        def needed(qid, sample_id):
            old = latest.get((qid, sample_id))
            return old is None or (args.retry_failed and old["status"] == "error")

        todo = [row for row in rows if any(needed(example_id(row), s) for s in range(args.responses))]
        print(f"{len(rows)} examples; {len(todo)} need work; output: {output}", flush=True)
        if not todo:
            return
        import torch
        model_loading_started = time.monotonic()
        model, processor = load_model(args)
        env = environment(torch)
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        attempt = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": env,
                   "model_loading_seconds": time.monotonic() - model_loading_started,
                   "device_map": {str(k): str(v) for k, v in getattr(model, "hf_device_map", {}).items()}}
        active_started = time.monotonic()
        attempt_status = "interrupted"
        try:
            for row in todo:
                qid, key = row["question_id"], example_id(row)
                inputs = None
                preprocessing_error = None
                prep_started = time.monotonic()
                try:
                    inputs = encode(row, processor, args)
                    input_tokens = int(inputs["input_ids"].shape[-1])
                    visual_tokens = int(inputs["image_grid_thw"].prod(dim=-1).sum().item()
                                        // processor.image_processor.merge_size**2)
                    inputs = inputs.to("cuda:0")
                except Exception as exc:
                    preprocessing_error = exc
                preprocessing_seconds = time.monotonic() - prep_started
                for sample_id in range(args.responses):
                    if not needed(key, sample_id):
                        continue
                    seed = response_seed(qid, sample_id, args.response_seed)
                    record = {"question_id": qid, "sample_id": sample_id, "seed": seed,
                              "run_fingerprint": meta["run_fingerprint"],
                              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "preprocessing_seconds": preprocessing_seconds, "example_id": key}
                    started = time.monotonic()
                    try:
                        if preprocessing_error:
                            raise preprocessing_error
                        random.seed(seed)
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        with torch.inference_mode():
                            continuation, extra = generate(model, processor, inputs, args, seed, row)
                        torch.cuda.synchronize()
                        record.update(decode_generation(continuation, processor.tokenizer, eos))
                        record.update(extra)
                        record.update({"status": "ok", "input_tokens": input_tokens,
                            "visual_tokens": visual_tokens,
                            "generation_seconds": time.monotonic() - started,
                            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                            "finish_reason": "stop" if record["terminated_with_eos"] else
                                ("length" if extra["answer_budget_exhausted"] else "other"),
                        })
                    except Exception as exc:
                        record.update({"status": "error", "error_type": type(exc).__name__,
                                       "error": str(exc), "elapsed_seconds": time.monotonic() - started})
                        print(f"ERROR {qid}/{sample_id}: {type(exc).__name__}: {exc}", flush=True)
                    append_jsonl(result_file, record)
                    latest[(key, sample_id)] = record
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"Saved {key}/{sample_id}: {record['status']} ({len(latest)}/{len(expected)})", flush=True)
                del inputs
                gc.collect()
                torch.cuda.empty_cache()
            attempt_status = "finished"
        finally:
            attempt.update({"ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "status": attempt_status, "gpu_active_wall_seconds": time.monotonic() - active_started})
            append_jsonl(output / "attempts.jsonl", attempt)
        errors = [r for r in latest.values() if r["status"] == "error"]
        if errors:
            raise RuntimeError(f"{len(errors)} inference failures recorded. Inspect predictions.jsonl; "
                               "--retry-failed retries them without changing the run configuration.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--gpu-weight-memory", default="10GiB")
    parser.add_argument("--cpu-weight-memory", default="8GiB")
    parser.add_argument("--responses", type=int, default=1)
    parser.add_argument("--response-seed", type=int, default=1001)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--budgets", default="512,2048,8192")
    parser.add_argument("--answer-tokens", type=int, default=1024)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    budgets = parse_budgets(args.budgets)
    if args.answer_tokens < 1:
        parser.error("The answer budget must be positive")
    args.max_new_tokens = max(budgets) + args.answer_tokens + 64
    if min(args.responses, args.max_context_tokens) < 1 or args.max_image_tokens < 128:
        parser.error("Positive response/token limits required; image budget must be >=128")
    if args.max_new_tokens >= args.max_context_tokens or args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid context or sampling settings")
    run(args)


if __name__ == "__main__":
    main()
