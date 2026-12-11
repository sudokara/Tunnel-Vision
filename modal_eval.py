"""Ad-hoc Modal launcher for the frozen-test DPO eval (dpo_test.zip README),
running the verified expanded-DPO adapter against test_manifest_b.jsonl.

Usage:
  .venv-modal/bin/modal run --detach modal_eval.py
"""
import modal

app = modal.App("tunnel-vision-eval")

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


@app.function(image=gpu_image, volumes={"/vol": volume}, gpu="A100-80GB", timeout=20 * 60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def eval_test_b():
    import os
    import subprocess
    import sys

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    try:
        subprocess.run(
            [sys.executable, "-m", "tunnel_vision.infer",
             "--manifest", "/vol/eval/test_manifest_b.jsonl",
             "--data-root", "/vol/data/unidoc_source",
             "--adapter", "/vol/runs/dpo_expanded/adapter",
             "--output-dir", "/vol/runs/dpo8b_test32_b",
             "--model-id", "Qwen/Qwen3-VL-8B-Thinking",
             "--model-revision", "92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b",
             "--precision", "bf16", "--attn-implementation", "sdpa", "--prompt-variant", "base",
             "--responses", "1", "--response-seed", "1001",
             "--temperature", "0.7", "--top-p", "0.95",
             "--max-context-tokens", "32768", "--max-new-tokens", "8192", "--max-image-tokens", "1024"],
            cwd="/root/tunnel-vision", check=True,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    eval_test_b.remote()
