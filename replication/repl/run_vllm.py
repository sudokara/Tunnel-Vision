"""Batched vLLM inference for the Idis prompt-strategy replication (Bae et al., Sec. 6.3).

Same protocol as the official HF runner (third_party/idis_official/inference/run_perception.py):
  * prompts         : imported verbatim from the official prompts.py (base / strategy)
  * chat template   : processor.apply_chat_template, enable_thinking=True for Intern-S1 (official models.py)
  * image           : RGB, resized to 512x512 before the processor (IMAGE_SIZE in run_perception.py)
  * decoding        : --greedy (README uses --greedy for the strategy runs) or N samples at T=0.7, top-p=0.95
  * max new tokens  : 2048 (run_perception.py default); the truncation rate is logged so you can raise it

Differences from the official runner, to note in the write-up:
  * vLLM batching instead of HF generate (about 20-50x faster; greedy outputs can differ slightly
    from HF because of kernel numerics).
  * Each row also stores n_output_tokens and finish_reason straight from vLLM.

Output: one JSONL per run; each row = the question fields plus
        {model_key, prompt_name, sample_idx, answer, n_output_tokens, finish_reason}.
Resumable: rows already in --out are skipped.

Example:
  python -m repl.run_vllm --model qwen3 --dataset waterbirds --prompt base --greedy \
      --question-file data/questions/waterbirds_all.jsonl \
      --image-root data/waterbird_complete95_forest2water2 \
      --out results/waterbirds/qwen3/base_greedy.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "idis_official"))
from inference.prompts import PROMPTS  # noqa: E402  (official prompt strings)

IMAGE_SIZE = (512, 512)

MODELS = {
    # short key : (HF path, official family key, needs trust_remote_code, chat-template kwargs)
    "qwen3":     ("Qwen/Qwen3-VL-8B-Thinking",     "qwen3-thinking", False, {}),
    "glm":       ("zai-org/GLM-4.1V-9B-Thinking",  "glm",            False, {}),
    "intern":    ("internlm/Intern-S1-mini",       "intern",         True,  {"enable_thinking": True}),
    "onevision": ("Fancy-MLLM/R1-Onevision-7B-RL", "onevision",      False, {}),
}
DATASET_TO_PROMPTS = {"waterbirds": "waterbirds", "perception": "Background_Challenge"}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def done_keys(out_path):
    keys = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    keys.add((str(r["question_id"]), r["sample_idx"]))
    return keys


def build_prompt(processor, question, chat_kwargs):
    # Same message shape as the official models.py; the image object is not rendered into the
    # text, only the model's image placeholder tokens are, which vLLM then expands.
    dummy = Image.new("RGB", IMAGE_SIZE)
    messages = [{"role": "user", "content": [{"type": "image", "image": dummy}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--model-path", default=None, help="override HF path / local checkpoint")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_TO_PROMPTS))
    ap.add_argument("--prompt", required=True, choices=["base", "strategy"])
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--chunk", type=int, default=512, help="questions per vLLM call (results flushed after each)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    args = ap.parse_args()

    hf_path, family, trust, chat_kwargs = MODELS[args.model]
    hf_path = args.model_path or hf_path
    question_text = PROMPTS[DATASET_TO_PROMPTS[args.dataset]][args.prompt]
    n = 1 if args.greedy else args.num_samples

    rows = load_jsonl(args.question_file)
    if args.limit:
        rows = rows[: args.limit]
    done = done_keys(args.out)
    todo = [r for r in rows if any((str(r["question_id"]), i) not in done for i in range(n))]
    print(f"{len(rows)} questions, {len(rows) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    print(f"loading {hf_path} (first run downloads weights -- can take a few minutes)...", flush=True)
    processor = AutoProcessor.from_pretrained(hf_path, trust_remote_code=trust)
    prompt_str = build_prompt(processor, question_text, chat_kwargs)  # identical for every image
    llm = LLM(model=hf_path, dtype="bfloat16", trust_remote_code=trust, seed=args.seed,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              tensor_parallel_size=args.tp, limit_mm_per_prompt={"image": 1})
    print(f"model loaded, generating {len(todo)} answers...", flush=True)
    # GLM wraps its final answer in <|begin_of_box|>...<|end_of_box|>, and the official scorer looks for
    # those markers. Keep special tokens for GLM so they survive decoding.
    keep_special = args.model == "glm"
    if args.greedy:
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, n=1,
                            skip_special_tokens=not keep_special)
    else:
        sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                            n=n, seed=args.seed, skip_special_tokens=not keep_special)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {"model_key": args.model, "model_path": hf_path, "family": family,
            "prompt_name": args.prompt, "decoding": "greedy" if args.greedy else f"sample_T{args.temperature}_p{args.top_p}",
            "max_tokens": args.max_tokens}
    t0, n_trunc, n_out = time.time(), 0, 0
    with open(args.out, "a") as fout:
        for start in range(0, len(todo), args.chunk):
            batch = todo[start: start + args.chunk]
            inputs = []
            for r in batch:
                img = Image.open(os.path.join(args.image_root, r["image"])).convert("RGB").resize(IMAGE_SIZE)
                inputs.append({"prompt": prompt_str, "multi_modal_data": {"image": img}})
            outs = llm.generate(inputs, sampling_params=sp)
            for r, o in zip(batch, outs):
                for i, c in enumerate(o.outputs):
                    if (str(r["question_id"]), i) in done:
                        continue
                    rec = dict(r)
                    rec.update(meta)
                    rec.update({"sample_idx": i, "answer": c.text, "n_output_tokens": len(c.token_ids),
                                "finish_reason": c.finish_reason})
                    n_trunc += c.finish_reason == "length"
                    n_out += 1
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.time() - t0
            print(f"[{start + len(batch)}/{len(todo)}] {el / 60:.1f} min elapsed, "
                  f"truncated so far: {n_trunc}/{n_out}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min; truncation rate {n_trunc / max(n_out, 1):.2%}")


if __name__ == "__main__":
    main()
