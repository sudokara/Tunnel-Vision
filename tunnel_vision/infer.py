"""Single-GPU document QA inference with frozen weights or LoRA. No automatic judging."""
import argparse
import gc
import json
import random
import signal
import time
from pathlib import Path

from .common import append_jsonl, digest, example_id, exclusive_lock, read_jsonl, utc_now, write_json, write_jsonl
from .parsing import decode_generation
from .prompts import PROMPT_VERSION, build_messages, task_prompt
from .runtime import (adapter_fingerprint, encode, environment, load_model, load_rows,
                      model_arguments, resolve_model)


def response_seed(question_id, sample_id, base_seed):
    return int(digest([question_id, base_seed + sample_id])[:8], 16) % (2**31)


def run_config(args, rows):
    keys = ("model_id", "model_revision", "precision", "responses", "response_seed",
            "max_new_tokens", "max_context_tokens", "max_image_tokens", "temperature",
            "top_p", "attn_implementation", "cpu_offload", "gpu_weight_memory", "cpu_weight_memory",
            "prompt_variant")
    implementation = {name: Path(__file__).with_name(name).read_text()
                      for name in ["infer.py", "parsing.py", "prompts.py", "common.py", "runtime.py"]}
    return {**{k: getattr(args, k) for k in keys},
            "prompt_version": PROMPT_VERSION if args.prompt_variant == "base" else f"{PROMPT_VERSION}-{args.prompt_variant}",
            "prompt_template": task_prompt("{question}", args.prompt_variant),
            "adapter": str(args.adapter) if getattr(args, "adapter", None) else None,
            "adapter_hash": adapter_fingerprint(getattr(args, "adapter", None)),
            "implementation_hash": digest(implementation),
            "prompt_hash": digest(build_messages("QUESTION", [("PAGE", "IMAGE")], args.prompt_variant)),
            "manifest_hash": digest(rows)}


def init_run(output, config, rows):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run.json"
    if path.exists():
        meta = json.loads(path.read_text())
        if meta["config"] != config:
            raise ValueError("Run configuration/manifest changed. Choose a NEW --output-dir.")
    else:
        meta = {"created_at": utc_now(), "config": config, "run_fingerprint": digest(config),
                "expected_questions": len(rows), "expected_responses": len(rows) * config["responses"]}
        write_json(path, meta)
        write_jsonl(output / "manifest.jsonl", rows)
    if digest(read_jsonl(output / "manifest.jsonl")) != config["manifest_hash"]:
        raise ValueError("The saved run manifest was modified")
    return meta


def interrupted(signum, frame):
    raise KeyboardInterrupt("Termination requested; finished responses are already saved")


def run(args, generator=None, experiment=None):
    signal.signal(signal.SIGTERM, interrupted)
    rows = load_rows(args.manifest)
    resolve_model(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".inference.lock"):
        config = run_config(args, rows)
        if experiment is not None:
            config["experiment"] = experiment
        meta = init_run(output, config, rows)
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
        attempt = {"started_at": utc_now(), "environment": env,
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
                              "run_fingerprint": meta["run_fingerprint"], "created_at": utc_now(),
                              "preprocessing_seconds": preprocessing_seconds}
                    if "example_id" in row:
                        record["example_id"] = key
                    started = time.monotonic()
                    generated = None
                    try:
                        if preprocessing_error:
                            raise preprocessing_error
                        random.seed(seed)
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        generation_metadata = {}
                        with torch.inference_mode():
                            if generator is None:
                                generated = model.generate(
                                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                                    temperature=args.temperature, top_p=args.top_p, top_k=0,
                                    repetition_penalty=1.0, num_return_sequences=1, use_cache=True,
                                )
                                generated_ids = generated[0, input_tokens:].tolist()
                            else:
                                generated_ids, generation_metadata = generator(model, processor, inputs, args, seed, row)
                        torch.cuda.synchronize()
                        record.update(decode_generation(generated_ids, processor.tokenizer,
                            getattr(getattr(model, "generation_config", None), "eos_token_id", None)))
                        record.update({"status": "ok", "input_tokens": input_tokens,
                            "visual_tokens": visual_tokens,
                            "generation_seconds": time.monotonic() - started,
                            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                            "finish_reason": "stop" if record["terminated_with_eos"] else
                                ("length" if len(generated_ids) >= args.max_new_tokens else "other"),
                        })
                        record.update(generation_metadata)
                    except Exception as exc:
                        record.update({"status": "error", "error_type": type(exc).__name__,
                                       "error": str(exc), "elapsed_seconds": time.monotonic() - started})
                        print(f"ERROR {qid}/{sample_id}: {type(exc).__name__}: {exc}", flush=True)
                    append_jsonl(result_file, record)
                    latest[(key, sample_id)] = record
                    del generated
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"Saved {key}/{sample_id}: {record['status']} ({len(latest)}/{len(expected)})", flush=True)
                del inputs
                gc.collect()
                torch.cuda.empty_cache()
            attempt_status = "finished"
        finally:
            attempt.update({"ended_at": utc_now(), "status": attempt_status,
                            "gpu_active_wall_seconds": time.monotonic() - active_started})
            append_jsonl(output / "attempts.jsonl", attempt)
        errors = [r for r in latest.values() if r["status"] == "error"]
        if errors:
            raise RuntimeError(f"{len(errors)} inference failures recorded. Inspect predictions.jsonl; "
                               "--retry-failed retries them without changing the run configuration.")


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cpu-offload", action="store_true", help="Keep unquantized weights; offload layers to CPU/disk")
    parser.add_argument("--gpu-weight-memory", default="10GiB", help="GPU weight budget when offloading; reserve room for KV cache/vision")
    parser.add_argument("--cpu-weight-memory", default="8GiB")
    parser.add_argument("--offload-dir", default=".cache/offload", help="Use local SSD, not Drive, for disk-offloaded layers")
    parser.add_argument("--responses", type=int, default=2)
    parser.add_argument("--response-seed", type=int, default=1001)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--retry-failed", action="store_true")
    return parser


def validate_args(args):
    if min(args.responses, args.max_new_tokens, args.max_context_tokens) < 1 or args.max_image_tokens < 128:
        raise ValueError("Positive response/token limits required; image budget must be >=128")
    if args.max_new_tokens >= args.max_context_tokens or args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("Invalid context or sampling settings")


def main():
    parser = argument_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
