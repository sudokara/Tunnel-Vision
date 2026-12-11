"""Ad-hoc Modal launcher for the reasoning-budget interpretability experiment, built
on our own run_reasoning_budget.py harness (no dependency on the teammate's missing
run_on_modal.py / modified infer.py). Runs on the rayna-b workspace/volume.

Usage:
  .venv-modal/bin/modal run modal_budget.py::build_manifest
  .venv-modal/bin/modal run --detach modal_budget.py::infer_budget --condition base
  .venv-modal/bin/modal run --detach modal_budget.py::infer_budget --condition clean --smoke
"""
import modal

app = modal.App("tunnel-vision-budget")

IGNORE = [".git", ".venv-modal", "__pycache__", "*.pyc", "data", "results",
          "output", ".pytest_cache", ".ipynb_checkpoints", ".cache"]

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "torchvision==0.25.0",
                 extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.6.0", "accelerate==1.13.0", "huggingface-hub>=1.5.0,<2",
                 "Pillow==11.3.0", "pyarrow==23.0.1", "peft==0.19.0")
    .add_local_dir(".", remote_path="/root/tunnel-vision", ignore=IGNORE)
)

volume = modal.Volume.from_name("tunnel-vision-experiments", create_if_missing=True)

ADAPTERS = {
    "base": None,
    "clean": "/vol/runs/clean8b_v1/train",
    "distractor": "/vol/runs/distractor8b_v1/train",
    "dpo": "/vol/runs/dpo_expanded/adapter",
}

CONDITIONS = ("clean", "random_2_middle", "nearby_2_middle")


@app.function(image=gpu_image, volumes={"/vol": volume}, cpu=2, timeout=10 * 60)
def build_manifest(questions: int = 16):
    import json
    with open("/vol/eval/test_manifest_32q.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = list(dict.fromkeys(r["question_id"] for r in rows))[:questions]
    selected = [r for r in rows if r["question_id"] in ids and r["variant_id"] in CONDITIONS]
    import os
    os.makedirs("/vol/runs/budget/inputs", exist_ok=True)
    with open("/vol/runs/budget/inputs/selected.jsonl", "w") as f:
        for r in selected:
            f.write(json.dumps(r) + "\n")
    volume.commit()
    print(f"{len(ids)} questions x {len(CONDITIONS)} conditions -> {len(selected)} base contexts")


@app.function(image=gpu_image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=20 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def infer_budget(condition: str = "base", smoke: bool = False):
    import json
    import os
    import subprocess
    import sys

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    manifest = "/vol/runs/budget/inputs/selected.jsonl"
    output_dir = f"/vol/runs/budget/{condition}"
    budgets = "512,2048,8192"
    answer_tokens = "1024"
    if smoke:
        rows = [json.loads(line) for line in open(manifest) if line.strip()][:1]
        manifest = "/vol/runs/budget/inputs/smoke_selected.jsonl"
        with open(manifest, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        output_dir = f"/vol/runs/budget/smoke_{condition}"
        budgets = "32,64"
        answer_tokens = "128"

    command = [sys.executable, "run_reasoning_budget.py",
               "--manifest", manifest,
               "--data-root", "/vol/data/unidoc_source",
               "--output-dir", output_dir,
               "--responses", "1", "--response-seed", "1001",
               "--temperature", "0.7", "--top-p", "0.95",
               "--max-context-tokens", "32768", "--max-image-tokens", "1024",
               "--budgets", budgets, "--answer-tokens", answer_tokens]
    adapter = ADAPTERS[condition]
    if adapter:
        command += ["--adapter", adapter]

    try:
        subprocess.run(command, cwd="/root/tunnel-vision", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(step: str = "build", condition: str = "base", smoke: bool = False, questions: int = 16):
    if step == "build":
        build_manifest.remote(questions)
    elif step == "infer":
        infer_budget.remote(condition, smoke)
    else:
        raise ValueError("step must be 'build' or 'infer'")
