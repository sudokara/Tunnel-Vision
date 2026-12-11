"""Shared Qwen3-VL model loading, page inputs, and completion encoding."""
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from pathlib import Path

from . import MODEL_ID, MODEL_REVISION
from .common import digest, example_id, read_jsonl
from .prompts import PROMPT_VARIANTS, build_messages


class ContextOverflow(ValueError):
    pass


def environment(torch):
    packages = {}
    for name in ("torch", "torchvision", "transformers", "accelerate", "huggingface-hub", "Pillow", "pyarrow", "peft"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        gpu_status = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        gpu_status = None
    cuda = torch.cuda.is_available()
    return {"python": platform.python_version(), "packages": packages,
            "gpu": torch.cuda.get_device_name(0) if cuda else None, "cuda": torch.version.cuda,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
            "nvidia_smi": gpu_status}


def model_arguments(parser):
    parser.add_argument("--model-id", default=os.environ.get("MODEL_ID"))
    parser.add_argument("--model-revision", help="Commit SHA; defaults to the pinned 8B revision or resolves the chosen model")
    parser.add_argument("--adapter", type=Path, help="Saved SFT/DPO adapter or checkpoint")
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--prompt-variant", choices=PROMPT_VARIANTS, default="base")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")


def adapter_fingerprint(path):
    if not path:
        return None
    path = Path(path)
    files = [path / "adapter_config.json"] + sorted(path.glob("adapter_model.*"))
    if not files[0].is_file() or len(files) < 2:
        raise ValueError(f"Not a saved PEFT adapter: {path}")
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def resolve_model(args):
    adapter = getattr(args, "adapter", None)
    if adapter:
        adapter_fingerprint(adapter)
        config = json.loads((Path(adapter) / "adapter_config.json").read_text())
        for name, expected in (("model_id", config["base_model_name_or_path"]),
                               ("model_revision", config.get("revision"))):
            requested = getattr(args, name, None)
            if requested and expected and requested != expected:
                raise ValueError(f"Adapter {name} mismatch: {requested} != {expected}")
            setattr(args, name, requested or expected)
    args.model_id = args.model_id or MODEL_ID
    if not args.model_revision and args.model_id == MODEL_ID:
        args.model_revision = MODEL_REVISION
    if not args.model_revision or not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        from huggingface_hub import HfApi
        args.model_revision = HfApi().model_info(args.model_id, revision=args.model_revision or "main").sha


def load_model(args, trainable=False):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU; run inside a Delta/Colab GPU allocation")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unsupported on this GPU; use --precision fp16")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    print(f"Loading {args.model_id}@{args.model_revision[:12]} on CUDA:0 ({args.precision}); "
          f"CPU offload={getattr(args, 'cpu_offload', False)}", flush=True)
    kwargs = dict(revision=args.model_revision, dtype=dtype, device_map={"": 0},
                  attn_implementation=args.attn_implementation)
    if getattr(args, "cpu_offload", False):
        if trainable:
            raise ValueError("CPU/disk offload is inference-only")
        Path(args.offload_dir).mkdir(parents=True, exist_ok=True)
        kwargs.update(device_map="auto", max_memory={0: args.gpu_weight_memory, "cpu": args.cpu_weight_memory},
                      offload_folder=str(args.offload_dir), offload_buffers=True)
    processor = AutoProcessor.from_pretrained(args.model_id, revision=args.model_revision)
    factor = processor.image_processor.patch_size * processor.image_processor.merge_size
    processor.image_processor.size = {"shortest_edge": 128 * factor**2,
                                      "longest_edge": args.max_image_tokens * factor**2}
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_id, **kwargs)
    if getattr(args, "adapter", None):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=trainable)
    model.eval()
    print("Model and processor loaded.", flush=True)
    return model, processor


def load_rows(path, expected_split=None):
    rows = read_jsonl(path)
    if not rows or len({example_id(r) for r in rows}) != len(rows):
        raise ValueError("Manifest is empty or contains duplicate example IDs")
    for r in rows:
        if expected_split and r.get("split") != expected_split:
            raise ValueError(f"Expected {expected_split} data, got {r.get('split')}")
        paths = r.get("context_image_paths", r["gold_image_paths"])
        ids = r.get("context_page_ids", r["gold_page_ids"])
        if not paths or len(paths) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Invalid input page mapping")
        if (not r["gold_image_paths"] or len(r["gold_image_paths"]) != len(r["gold_page_ids"]) or
            not set(r["gold_image_paths"]) <= set(paths) or
            any(dict(zip(paths, ids))[p] != g for p, g in zip(r["gold_image_paths"], r["gold_page_ids"]))):
            raise ValueError("Input context lost gold evidence")
    return rows


def page_messages(row, data_root, prompt_variant):
    from PIL import Image
    root = Path(data_root).resolve()
    paths = row.get("context_image_paths", row["gold_image_paths"])
    ids = row.get("context_page_ids", row["gold_page_ids"])
    images = []
    for relative in paths:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path escapes --data-root")
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return build_messages(row["question"], list(zip(ids, images)), prompt_variant), images


def encode(row, processor, args, response=None):
    """One example; mask all input tokens, never truncate images or supervised answers."""
    import torch
    messages, images = page_messages(row, args.data_root, args.prompt_variant)
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = prefix
    if response is not None:
        response = response.strip()
        if not response:
            raise ValueError("Empty training response")
        if "<think>" in prefix.rsplit("<|im_start|>", 1)[-1] and "</think>" not in response:
            # Answer-only supervision conditions on a closed thinking block; closing it has no loss.
            prefix += "</think>\n\n"
        elif response.startswith("<think>") and prefix.rstrip().endswith("<think>"):
            response = response[len("<think>"):].lstrip()
        eos = processor.tokenizer.eos_token
        if not eos:
            raise ValueError("Processor needs an end-of-turn EOS token")
        text = prefix + response + ("" if response.endswith(eos) else eos)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=False)
    length = inputs["input_ids"].shape[-1]
    if length + (args.max_new_tokens if response is None else 0) > args.max_context_tokens:
        raise ContextOverflow(f"Context exceeds {args.max_context_tokens} tokens; no pages/targets were truncated")
    if response is not None:
        prompt = processor(text=[prefix], images=images, return_tensors="pt", padding=False)
        start = prompt["input_ids"].shape[-1]
        if start >= length or not torch.equal(inputs["input_ids"][:, :start], prompt["input_ids"]):
            raise ValueError("Prompt/completion token boundary is not stable")
        inputs["completion_start"] = start
    return inputs


def completion_logps(model, batch):
    """Sum completion log probabilities; compute vocabulary logits only for supervised positions."""
    import torch
    import torch.nn.functional as F
    inputs = {k: v for k, v in batch.items() if k != "completion_start"}
    start = batch["completion_start"]
    labels = inputs["input_ids"][:, start:]
    positions = torch.arange(start - 1, inputs["input_ids"].shape[-1] - 1, device=labels.device)
    logits = model(**inputs, logits_to_keep=positions, use_cache=False).logits
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), reduction="none")
    return -losses.sum(), labels.numel()
