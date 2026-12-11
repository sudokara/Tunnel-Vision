"""Ad-hoc Modal launcher for the page-masking interpretability experiment, built on
our own existing tunnel_vision.infer (no dependency on the teammate's missing
run_on_modal.py / modified infer.py). Runs on the raynab workspace/volume.

Usage:
  .venv-modal/bin/modal run modal_masking.py::build_manifest
  .venv-modal/bin/modal run --detach modal_masking.py::infer_masking --condition base
  .venv-modal/bin/modal run --detach modal_masking.py::infer_masking --condition clean
  .venv-modal/bin/modal run --detach modal_masking.py::infer_masking --condition distractor
  .venv-modal/bin/modal run --detach modal_masking.py::infer_masking --condition dpo
"""
import modal

app = modal.App("tunnel-vision-masking")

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


@app.function(image=gpu_image, volumes={"/vol": volume}, cpu=2, timeout=20 * 60)
def build_manifest(questions: int = 32, conditions: str = "random_2_middle,nearby_2_middle"):
    import subprocess
    import sys
    subprocess.run(
        [sys.executable, "make_masking_manifest.py",
         "--manifest", "/vol/eval/test_manifest_32q.jsonl",
         "--data-root", "/vol/data/unidoc_source",
         "--output", "/vol/runs/masking/inputs/masking.jsonl",
         "--questions", str(questions), "--conditions", conditions],
        cwd="/root/tunnel-vision", check=True,
    )
    volume.commit()


@app.function(image=gpu_image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=20 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def infer_masking(condition: str = "base", smoke: bool = False):
    import json
    import os
    import subprocess
    import sys

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    manifest = "/vol/runs/masking/inputs/masking.jsonl"
    output_dir = f"/vol/runs/masking/{condition}"
    if smoke:
        rows = [json.loads(line) for line in open(manifest) if line.strip()][:8]
        manifest = "/vol/runs/masking/inputs/smoke_masking.jsonl"
        with open(manifest, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        output_dir = f"/vol/runs/masking/smoke_{condition}"

    command = [sys.executable, "-m", "tunnel_vision.infer",
               "--manifest", manifest,
               "--data-root", "/vol/data/unidoc_source",
               "--output-dir", output_dir,
               "--responses", "1", "--response-seed", "1001",
               "--temperature", "0.7", "--top-p", "0.95",
               "--max-context-tokens", "32768", "--max-new-tokens", "8192", "--max-image-tokens", "1024"]
    adapter = ADAPTERS[condition]
    if adapter:
        command += ["--adapter", adapter]

    try:
        subprocess.run(command, cwd="/root/tunnel-vision", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(step: str = "build", condition: str = "base", smoke: bool = False,
         questions: int = 32, conditions: str = "random_2_middle,nearby_2_middle"):
    if step == "build":
        build_manifest.remote(questions, conditions)
    elif step == "infer":
        infer_masking.remote(condition, smoke)
    else:
        raise ValueError("step must be 'build' or 'infer'")
