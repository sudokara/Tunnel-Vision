"""Shared Modal setup for both interventions; no judging or training on the GPU."""
import json
import os
from pathlib import Path
import re

import modal

from run_on_modal import image as base_image, run_cli, save_inputs, secret
from page_masking.data import select_panel
from tunnel_vision.common import digest, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
STORE = Path("/storage")
DATA_ROOT = STORE / "data/unidoc_source"
DATASET = STORE / "data/evaluation"
VOLUME_NAME = os.environ.get("TV_MODAL_VOLUME", "tunnel-vision-interpretability")
GPU = os.environ.get("TV_MODAL_GPU", "A100-80GB")
REMOTE_ENV = {"TV_MODAL_VOLUME": VOLUME_NAME, "TV_MODAL_GPU": GPU}
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (base_image
    .add_local_file(ROOT / "run_on_modal.py", "/app/run_on_modal.py")
    .add_local_dir(ROOT / "page_masking", "/app/page_masking", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "reasoning_budget", "/app/reasoning_budget", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "testing", "/app/testing", ignore=["**/__pycache__/**", "**/*.pyc"]))
app = modal.App("tunnel-vision-interpretability", image=image)


@app.function(volumes={str(STORE): volume}, secrets=[secret], env=REMOTE_ENV, cpu=4, memory=16384, timeout=21600)
def prepare():
    volume.reload()
    try:
        run_cli("page_masking.data", ["--data-root", DATA_ROOT, "--output-dir", DATASET], STORE / "logs/prepare.log")
    finally:
        volume.commit()
    return f"Prepared {VOLUME_NAME}:{DATASET} (shared by both experiments)"


@app.function(gpu=GPU, volumes={str(STORE): volume}, secrets=[secret], env=REMOTE_ENV, cpu=4, memory=49152,
              timeout=86400, retries=0)
def experiment(kind, name, model, adapter, questions, conditions, responses, seed, precision,
               context_tokens, image_tokens, max_new_tokens, budgets, answer_tokens, retry_failed):
    volume.reload()
    meta = json.loads((DATASET / "dataset.json").read_text())
    rows = read_jsonl(DATASET / "test_manifest.jsonl")
    if meta.get("status") != "complete" or digest(rows) != meta["config"]["manifest_hash"]:
        raise ValueError("Run --stage prepare successfully first")
    selected = select_panel(rows, questions, conditions.split(","))
    run = STORE / "runs" / kind / name
    manifest = save_inputs(run / "inputs/selected.jsonl", selected)
    command = ["--manifest", manifest, "--data-root", DATA_ROOT, "--output-dir", run,
               "--model-id", model, "--precision", precision, "--max-context-tokens", context_tokens,
               "--max-image-tokens", image_tokens, "--responses", responses, "--response-seed", seed,
               "--temperature", 0.7, "--top-p", 0.95, "--max-new-tokens", max_new_tokens]
    if adapter:
        path = (STORE / adapter).resolve()
        if not path.is_relative_to(STORE) or not path.is_dir():
            raise ValueError("--adapter must identify an existing adapter directory inside the Volume")
        command += ["--adapter", path]
    if retry_failed:
        command += ["--retry-failed"]
    if kind == "reasoning_budget":
        command += ["--budgets", budgets, "--answer-tokens", answer_tokens]
    try:
        run_cli(f"{kind}.experiment", command, run / "experiment.log")
        run_cli("tunnel_vision.summarize", ["--run-dir", run], run / "summary.log")
        return f"Results: {VOLUME_NAME}:/runs/{kind}/{name}"
    finally:
        volume.commit()


def launch(kind, stage, name, model, adapter, questions, conditions, responses, seed, precision,
           context_tokens, image_tokens, max_new_tokens, budgets="512,2048,8192", answer_tokens=1024,
           retry_failed=False):
    if stage not in ("prepare", "run") or kind not in ("page_masking", "reasoning_budget"):
        raise ValueError("Use --stage prepare or run")
    if stage == "prepare":
        print(prepare.remote())
        return
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a simple nonempty --name without slashes")
    if min(questions, responses, context_tokens, max_new_tokens) < 1 or image_tokens < 128:
        raise ValueError("Counts must be positive; image tokens must be >=128")
    if precision not in ("bf16", "fp16"):
        raise ValueError("Use bf16 or fp16")
    if adapter and (Path(adapter).is_absolute() or ".." in Path(adapter).parts):
        raise ValueError("Use a Volume-relative --adapter path, e.g. adapters/clean")
    from reasoning_budget.experiment import parse_budgets
    maximum = max_new_tokens
    if kind == "reasoning_budget":
        if answer_tokens < 1:
            raise ValueError("Use a positive answer budget")
        maximum = max(parse_budgets(budgets)) + answer_tokens + 64
    if maximum >= context_tokens:
        raise ValueError("Context ceiling must exceed the generation allowance")
    frozen = read_jsonl(ROOT / "testing/test_manifest.jsonl")
    select_panel(frozen, questions, conditions.split(","))
    print(experiment.remote(kind, name, model, adapter, questions, conditions, responses, seed, precision,
                            context_tokens, image_tokens, max_new_tokens, budgets, answer_tokens, retry_failed))
