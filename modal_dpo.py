"""Ad-hoc Modal launchers for the DPO preference-collection steps (TRAINING.md #6),
running against the raynab copy of the distractor8b_v1 adapter.

Not part of the repo's documented workflow (TRAINING.md assumes Delta/local).

Usage:
  .venv-modal/bin/modal run modal_dpo.py::sample_dpo_inputs
  .venv-modal/bin/modal run modal_dpo.py::infer_candidates --split train
  .venv-modal/bin/modal run modal_dpo.py::infer_candidates --split val
"""
import modal

app = modal.App("tunnel-vision-dpo")

IGNORE = [".git", ".venv-modal", "__pycache__", "*.pyc", "data", "results",
          "output", ".pytest_cache", ".ipynb_checkpoints", ".cache"]

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow>=14,<24", "huggingface-hub>=0.26,<2", "Pillow>=10,<12")
    .add_local_dir(".", remote_path="/root/tunnel-vision", ignore=IGNORE)
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "torchvision==0.25.0",
                 extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.6.0", "accelerate==1.13.0", "huggingface-hub>=1.5.0,<2",
                 "Pillow==11.3.0", "pyarrow==23.0.1", "peft==0.19.0")
    .add_local_dir(".", remote_path="/root/tunnel-vision", ignore=IGNORE)
)

volume = modal.Volume.from_name("tunnel-vision-experiments", create_if_missing=True)


@app.function(image=cpu_image, volumes={"/vol": volume}, timeout=10 * 60, cpu=1)
def sample_dpo_inputs():
    import random
    import sys
    sys.path.insert(0, "/root/tunnel-vision")
    from tunnel_vision.common import read_jsonl, write_jsonl

    dataset = "/vol/data/unidoc_v2"
    output = "/vol/runs/dpo8b_v1/inputs"
    for split, count in (("train", 400), ("val", 96)):
        rows = read_jsonl(f"{dataset}/{split}_dpo_contexts.jsonl")
        random.Random(42).shuffle(rows)
        selected = {}
        for row in rows:
            selected.setdefault(row["question_id"], row)
            if len(selected) == count:
                break
        write_jsonl(f"{output}/{split}.jsonl", selected.values())
        print(f"{split}: wrote {len(selected)} sampled contexts", flush=True)
    volume.commit()


@app.function(image=gpu_image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=20 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def infer_candidates(split: str = "train", smoke: bool = False):
    import json
    import os
    import subprocess
    import sys

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    manifest = f"/vol/runs/dpo8b_v1/inputs/{split}.jsonl"
    output_dir = f"/vol/runs/dpo8b_v1/candidates_{split}"
    if smoke:
        rows = [json.loads(line) for line in open(manifest) if line.strip()][:2]
        manifest = f"/vol/runs/dpo8b_v1/inputs/smoke_{split}.jsonl"
        with open(manifest, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        output_dir = f"/vol/runs/dpo8b_v1/smoke_candidates_{split}"

    try:
        subprocess.run(
            [sys.executable, "-m", "tunnel_vision.infer",
             "--manifest", manifest,
             "--data-root", "/vol/data/unidoc_source",
             "--adapter", "/vol/runs/distractor8b_v1/train",
             "--output-dir", output_dir,
             "--responses", "2"],
            cwd="/root/tunnel-vision", check=True,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(step: str = "sample", split: str = "train", smoke: bool = False):
    if step == "sample":
        sample_dpo_inputs.remote()
    elif step == "infer":
        infer_candidates.remote(split, smoke)
    else:
        raise ValueError("step must be 'sample' or 'infer'")
