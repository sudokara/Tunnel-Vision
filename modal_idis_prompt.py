"""Ad-hoc Modal launcher for the Idis attribute-guiding prompt ablation (base vs idis vs
document_guided) on the frozen model, using the MERGED test_a.jsonl + test_b.jsonl panel
(128 questions, 1152 rows -- the same combined panel the committed Figure 4 baseline numbers
use, same distractor_count x gold_position factorial). Uses unmodified tunnel_vision.infer --
--prompt-variant is already a first-class CLI arg there. Runs on the rayna-b workspace/volume
(same data_root as the budget/masking runs).

Usage:
  .venv-modal/bin/modal run modal_idis_prompt.py::upload_manifest
  .venv-modal/bin/modal run --detach modal_idis_prompt.py::infer_variant --variant base --smoke
  # Sharded (3 shards/variant, each its own output dir -- merge afterward):
  .venv-modal/bin/modal run --detach modal_idis_prompt.py::infer_variant --variant idis --shard-index 0 --num-shards 3
  .venv-modal/bin/modal run --detach modal_idis_prompt.py::infer_variant --variant idis --shard-index 1 --num-shards 3
  .venv-modal/bin/modal run --detach modal_idis_prompt.py::infer_variant --variant idis --shard-index 2 --num-shards 3
"""
import modal

app = modal.App("tunnel-vision-idis-prompt")

IGNORE = [".git", ".venv-modal", "__pycache__", "*.pyc", "data", "results",
          "output", ".pytest_cache", ".ipynb_checkpoints", ".cache"]

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "torchvision==0.25.0",
                 extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.6.0", "accelerate==1.13.0", "huggingface-hub>=1.5.0,<2",
                 "Pillow==11.3.0", "pyarrow==23.0.1", "peft==0.19.0")
    .add_local_dir(".", remote_path="/root/tunnel-vision", ignore=IGNORE)
    .add_local_file("/Users/raynabhattacharyya/Downloads/test_a.jsonl", remote_path="/root/test_a.jsonl")
    .add_local_file("/Users/raynabhattacharyya/Downloads/test_b.jsonl", remote_path="/root/test_b.jsonl")
)

volume = modal.Volume.from_name("tunnel-vision-experiments", create_if_missing=True)

VARIANTS = ("base", "idis", "document_guided")


@app.function(image=gpu_image, volumes={"/vol": volume}, cpu=1, timeout=5 * 60)
def upload_manifest():
    import json
    import os
    os.makedirs("/vol/runs/idis_prompt/inputs", exist_ok=True)
    per_file = {}
    for name in ("/root/test_a.jsonl", "/root/test_b.jsonl"):
        per_file[name] = [json.loads(line) for line in open(name) if line.strip()]
    qid_sets = {name: {r["question_id"] for r in rs} for name, rs in per_file.items()}
    (name_a, qids_a), (name_b, qids_b) = qid_sets.items()
    if qids_a & qids_b:
        raise ValueError(f"test_a.jsonl and test_b.jsonl share {len(qids_a & qids_b)} question_ids; refusing to merge")
    # example_id collisions (same question_id + variant_id) would also be unsafe across files
    example_ids = [r["example_id"] for rs in per_file.values() for r in rs]
    if len(example_ids) != len(set(example_ids)):
        raise ValueError("test_a.jsonl and test_b.jsonl share example_ids; refusing to merge")
    rows = [r for rs in per_file.values() for r in rs]
    with open("/vol/runs/idis_prompt/inputs/test_merged.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    volume.commit()
    print(f"Uploaded merged manifest: {len(rows)} rows, {len(qids_a | qids_b)} unique questions "
          "-> /vol/runs/idis_prompt/inputs/test_merged.jsonl")


@app.function(image=gpu_image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=20 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def infer_variant(variant: str = "base", shard_index: int = 0, num_shards: int = 1, smoke: bool = False):
    import json
    import os
    import subprocess
    import sys

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    full_manifest = "/vol/runs/idis_prompt/inputs/test_merged.jsonl"
    rows = [json.loads(line) for line in open(full_manifest) if line.strip()]

    if num_shards > 1:
        # Shard by question_id (not row) so every row for one question stays in one shard.
        qids = sorted({r["question_id"] for r in rows})
        shard_qids = set(qids[shard_index::num_shards])
        rows = [r for r in rows if r["question_id"] in shard_qids]
        suffix = f"_shard{shard_index}of{num_shards}"
    else:
        suffix = ""

    manifest = f"/vol/runs/idis_prompt/inputs/test_merged{suffix}.jsonl"
    output_dir = f"/vol/runs/idis_prompt/{variant}{suffix}"
    if smoke:
        rows = rows[:4]
        manifest = f"/vol/runs/idis_prompt/inputs/smoke_test_merged{suffix}.jsonl"
        output_dir = f"/vol/runs/idis_prompt/smoke_{variant}{suffix}"
    with open(manifest, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    command = [sys.executable, "-m", "tunnel_vision.infer",
               "--manifest", manifest,
               "--data-root", "/vol/data/unidoc_source",
               "--output-dir", output_dir,
               "--responses", "1", "--response-seed", "1001",
               "--temperature", "0.7", "--top-p", "0.95",
               "--max-context-tokens", "32768", "--max-new-tokens", "4096", "--max-image-tokens", "1024",
               "--prompt-variant", variant]

    try:
        subprocess.run(command, cwd="/root/tunnel-vision", check=True)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(step: str = "upload", variant: str = "base", shard_index: int = 0, num_shards: int = 1, smoke: bool = False):
    if step == "upload":
        upload_manifest.remote()
    elif step == "infer":
        infer_variant.remote(variant, shard_index, num_shards, smoke)
    else:
        raise ValueError("step must be 'upload' or 'infer'")
