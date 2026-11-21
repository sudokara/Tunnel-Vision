"""Single-GPU clean evidence inference. Never imports or invokes an LLM judge."""
import argparse
import gc
import importlib.metadata
import json
import platform
import random
import signal
import subprocess
import time
from pathlib import Path

from . import MODEL_ID, MODEL_REVISION
from .common import append_jsonl, digest, exclusive_lock, read_jsonl, utc_now, write_json, write_jsonl
from .parsing import decode_generation
from .prompts import PROMPT_VERSION, PROMPT_VARIANTS, build_messages, task_prompt


class ContextOverflow(ValueError):
    pass


def response_seed(question_id, sample_id, base_seed):
    return int(digest([question_id, base_seed + sample_id])[:8], 16) % (2**31)


def run_config(args, rows):
    keys = ("model_id", "model_revision", "precision", "responses", "response_seed",
            "max_new_tokens", "max_context_tokens", "max_image_tokens", "temperature",
            "top_p", "attn_implementation", "cpu_offload", "gpu_weight_memory", "cpu_weight_memory",
            "prompt_variant")
    implementation = {name: Path(__file__).with_name(name).read_text()
                      for name in ["infer.py", "parsing.py", "prompts.py", "common.py"]}
    return {**{k: getattr(args, k) for k in keys},
            "prompt_version": PROMPT_VERSION if args.prompt_variant == "base" else f"{PROMPT_VERSION}-{args.prompt_variant}",
            "prompt_template": task_prompt("{question}", args.prompt_variant),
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


def environment(torch):
    packages = {}
    for name in ["torch", "torchvision", "transformers", "accelerate",
                 "huggingface-hub", "Pillow", "pyarrow"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        gpu_status = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        gpu_status = None
    return {"python": platform.python_version(), "packages": packages,
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "nvidia_smi": gpu_status}


def load_model(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Use a Colab GPU runtime or a Delta GPU allocation.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly ONE GPU (e.g. Slurm --gpus-per-node=1).")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unsupported on this GPU; use --precision fp16 on T4.")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    kwargs = {"revision": args.model_revision, "dtype": dtype,
              "device_map": {"": 0}, "attn_implementation": args.attn_implementation}
    if args.cpu_offload:
        kwargs.update(device_map="auto", max_memory={0: args.gpu_weight_memory, "cpu": args.cpu_weight_memory},
                      offload_folder=str(Path(args.offload_dir)), offload_buffers=True)
        Path(args.offload_dir).mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model_id, revision=args.model_revision)
    # Use the model's own image processor, once. No qwen-vl-utils 14px default or square resize.
    image_processor = processor.image_processor
    factor = image_processor.patch_size * image_processor.merge_size
    image_processor.size = {"shortest_edge": 128 * factor**2,
                            "longest_edge": args.max_image_tokens * factor**2}
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_id, **kwargs)
    model.eval()
    return model, processor


def run(args):
    rows = read_jsonl(args.manifest)
    if not rows or len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest is empty or contains duplicate question IDs")
    for row in rows:
        if not row["gold_image_paths"] or len(row["gold_image_paths"]) != len(row["gold_page_ids"]):
            raise ValueError("Invalid gold evidence mapping in manifest")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".inference.lock"):
        meta = init_run(output, run_config(args, rows), rows)
        result_file = output / "predictions.jsonl"
        existing = read_jsonl(result_file, repair_tail=True)
        latest = {(r["question_id"], r["sample_id"]): r for r in existing}
        expected = {(r["question_id"], s) for r in rows for s in range(args.responses)}
        if set(latest) - expected:
            raise ValueError("Predictions contain unexpected question/response identifiers")
        if any(r["run_fingerprint"] != meta["run_fingerprint"] for r in existing):
            raise ValueError("Predictions belong to another run")

        def needed(qid, sample_id):
            old = latest.get((qid, sample_id))
            return old is None or (args.retry_failed and old["status"] == "error")

        todo = [row for row in rows if any(needed(row["question_id"], s) for s in range(args.responses))]
        print(f"{len(rows)} questions; {len(todo)} need work; output: {output}", flush=True)
        if not todo:
            return
        import torch
        from PIL import Image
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
                qid = row["question_id"]
                inputs = None
                preprocessing_error = None
                prep_started = time.monotonic()
                try:
                    images = []
                    for relative in row["gold_image_paths"]:
                        filename = (Path(args.data_root) / relative).resolve()
                        if not filename.is_relative_to(Path(args.data_root).resolve()):
                            raise ValueError("Evidence path escapes --data-root")
                        with Image.open(filename) as image:
                            images.append(image.convert("RGB"))
                    messages = build_messages(row["question"], list(zip(row["gold_page_ids"], images)),
                                              args.prompt_variant)
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[prompt], images=images, return_tensors="pt", padding=True)
                    input_tokens = int(inputs["input_ids"].shape[-1])
                    visual_tokens = int(inputs["image_grid_thw"].prod(dim=-1).sum().item()
                                        // processor.image_processor.merge_size**2)
                    if input_tokens + args.max_new_tokens > args.max_context_tokens:
                        raise ContextOverflow(f"{input_tokens} input + {args.max_new_tokens} output tokens "
                                              f"exceeds {args.max_context_tokens}; no gold pages removed")
                    inputs = inputs.to("cuda:0")
                except Exception as exc:
                    preprocessing_error = exc
                preprocessing_seconds = time.monotonic() - prep_started
                for sample_id in range(args.responses):
                    if not needed(qid, sample_id):
                        continue
                    seed = response_seed(qid, sample_id, args.response_seed)
                    record = {"question_id": qid, "sample_id": sample_id, "seed": seed,
                              "run_fingerprint": meta["run_fingerprint"], "created_at": utc_now(),
                              "preprocessing_seconds": preprocessing_seconds}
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
                        with torch.inference_mode():
                            generated = model.generate(
                                **inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                                temperature=args.temperature, top_p=args.top_p, top_k=0,
                                repetition_penalty=1.0, num_return_sequences=1, use_cache=True,
                            )
                        torch.cuda.synchronize()
                        generated_ids = generated[0, input_tokens:].tolist()
                        record.update(decode_generation(generated_ids, processor.tokenizer,
                            getattr(getattr(model, "generation_config", None), "eos_token_id", None)))
                        record.update({"status": "ok", "input_tokens": input_tokens,
                            "visual_tokens": visual_tokens,
                            "generation_seconds": time.monotonic() - started,
                            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
                            "finish_reason": "stop" if record["terminated_with_eos"] else
                                ("length" if len(generated_ids) >= args.max_new_tokens else "other"),
                        })
                    except Exception as exc:
                        record.update({"status": "error", "error_type": type(exc).__name__,
                                       "error": str(exc), "elapsed_seconds": time.monotonic() - started})
                        print(f"ERROR {qid}/{sample_id}: {type(exc).__name__}: {exc}", flush=True)
                    append_jsonl(result_file, record)
                    latest[(qid, sample_id)] = record
                    del generated
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"Saved {qid}/{sample_id}: {record['status']} ({len(latest)}/{len(expected)})", flush=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--prompt-variant", choices=PROMPT_VARIANTS, default="base",
                        help="base: task only; idis: exact two-sentence excerpt; document_guided: project adaptation")
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--cpu-offload", action="store_true", help="Keep unquantized weights; offload layers to CPU/disk")
    parser.add_argument("--gpu-weight-memory", default="10GiB", help="GPU weight budget when offloading; reserve room for KV cache/vision")
    parser.add_argument("--cpu-weight-memory", default="8GiB")
    parser.add_argument("--offload-dir", default=".cache/offload", help="Use local SSD, not Drive, for disk-offloaded layers")
    parser.add_argument("--responses", type=int, default=2)
    parser.add_argument("--response-seed", type=int, default=1001)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if min(args.responses, args.max_new_tokens, args.max_context_tokens) < 1 or args.max_image_tokens < 128:
        parser.error("Positive response/token limits required; image budget must be >=128")
    if args.max_new_tokens >= args.max_context_tokens or args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid context or sampling settings")
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Termination requested; finished responses are already saved")
    signal.signal(signal.SIGTERM, interrupted)
    run(args)


if __name__ == "__main__":
    main()
