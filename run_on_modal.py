"""Modal SFT + inference launcher. Run `modal run run_on_modal.py --help` locally."""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
STORE = Path("/storage")
DATA_ROOT = STORE / "data/unidoc_source"
DATASET = STORE / "data/unidoc_v2"
VOLUME_NAME = "tunnel-vision-experiments"
GPU = os.environ.get("TV_MODAL_GPU", "A100-80GB")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
# Only the local environment supplies the credential; Modal injects it remotely.
token = os.environ.get("HF_TOKEN", "") if modal.is_local() else ""
secret = modal.Secret.from_dict({"HF_TOKEN": token})

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.10.0", "torchvision==0.25.0",
                 index_url="https://download.pytorch.org/whl/cu128")
    .add_local_file(ROOT / "requirements.txt", "/app/requirements.txt", copy=True)
    .add_local_file(ROOT / "requirements-training.txt", "/app/requirements-training.txt", copy=True)
    .run_commands("python -m pip install -r /app/requirements-training.txt")
    .env({"HF_HOME": str(STORE / "huggingface"), "PYTHONPATH": "/app",
          "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4"})
    .workdir("/app")
    .add_local_dir(ROOT / "tunnel_vision", "/app/tunnel_vision", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "dataset_creation", "/app/dataset_creation", ignore=["**/__pycache__/**", "**/*.pyc"])
)
app = modal.App("tunnel-vision-sft", image=image)


def run_cli(module, arguments, log_path):
    """Stream output to Modal and persist the same output without shell pipelines."""
    command = [sys.executable, "-m", module, *map(str, arguments)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(shlex.join(command), flush=True)
    with log_path.open("a") as log:
        with subprocess.Popen(command, cwd="/app", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)


def save_inputs(path, rows):
    from tunnel_vision.common import read_jsonl, write_jsonl
    if path.exists() and read_jsonl(path) != rows:
        raise ValueError(f"Saved inputs changed: {path}. Use a new --name.")
    write_jsonl(path, rows)
    return path


@app.function(volumes={str(STORE): volume}, secrets=[secret], cpu=4, memory=16384, timeout=21600)
def prepare():
    volume.reload()
    try:
        run_cli("dataset_creation.build", ["--data-root", DATA_ROOT, "--output-dir", DATASET,
                "--train", 800, "--val", 96, "--test", 128, "--seed", 42, "--download-images"],
                STORE / "logs/prepare.log")
    finally:
        volume.commit()
    return str(DATASET)


@app.function(gpu=GPU, volumes={str(STORE): volume}, secrets=[secret],
              cpu=4, memory=49152, timeout=86400, retries=0)
def experiment(stage, name, variant, model, precision, context_tokens, image_tokens,
               resume, eval_split, questions, responses, max_new_tokens):
    from tunnel_vision.common import read_jsonl
    volume.reload()
    metadata = json.loads((DATASET / "dataset.json").read_text())
    verification = json.loads((DATASET / "image_verification.json").read_text())
    if verification.get("status") != "complete" or verification.get("dataset_fingerprint") != metadata["fingerprint"]:
        raise ValueError("Run --stage prepare successfully before requesting a GPU.")
    run = STORE / "runs" / name
    shared = ["--precision", precision, "--max-context-tokens", context_tokens,
              "--max-image-tokens", image_tokens]
    try:
        if stage in ("smoke", "train"):
            files = {}
            for split, filename in (("train", f"train_{variant}_sft.jsonl"), ("val", "val_select.jsonl")):
                rows = read_jsonl(DATASET / filename)
                if stage == "smoke":
                    rows = sorted(rows, key=lambda row: len(row["context_image_paths"]), reverse=True)[:2]
                files[split] = save_inputs(run / "inputs" / f"{split}.jsonl", rows)
            command = ["--mode", "sft", "--model-id", model, "--train-file", files["train"],
                       "--eval-file", files["val"], "--data-root", DATA_ROOT,
                       "--output-dir", run / "train", "--eval-steps", 25, *shared]
            if stage == "smoke":
                command += ["--max-steps", 2, "--gradient-accumulation-steps", 1, "--eval-steps", 1]
            if resume:
                command += ["--resume", run / "train" / resume]
            run_cli("tunnel_vision.train", [*command, "--dry-run"], run / "logs/preflight.log")
            run_cli("tunnel_vision.train", command, run / "logs/train.log")
            volume.commit()

        if stage == "smoke":
            rows = read_jsonl(run / "inputs/val.jsonl")
            max_new_tokens = min(max_new_tokens, 256)
        else:
            filename = "val_select.jsonl" if eval_split == "val" else "test.jsonl"
            rows = read_jsonl(DATASET / filename)
            ids = list(dict.fromkeys(row["question_id"] for row in rows))[:questions]
            rows = [row for row in rows if row["question_id"] in ids]
        count = len({row["question_id"] for row in rows})
        evaluation = f"{eval_split}_q{count}_r{responses}_t{max_new_tokens}"
        manifest = save_inputs(run / "inputs" / f"{evaluation}.jsonl", rows)
        output = run / "inference" / evaluation
        adapter = [] if stage == "base" else ["--adapter", run / "train"]
        run_cli("tunnel_vision.infer", ["--manifest", manifest, "--data-root", DATA_ROOT,
                *adapter, "--model-id", model, "--output-dir", output,
                "--responses", responses, "--max-new-tokens", max_new_tokens, *shared],
                run / "logs" / f"{evaluation}.log")
        run_cli("tunnel_vision.summarize", ["--run-dir", output], run / "logs" / f"{evaluation}.log")
        return str(run)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(stage: str = "prepare", name: str = "", variant: str = "clean",
         model: str = "Qwen/Qwen3-VL-8B-Thinking", precision: str = "bf16",
         context_tokens: int = 32768, image_tokens: int = 1024, resume: str = "",
         eval_split: str = "val", questions: int = 16, responses: int = 1,
         max_new_tokens: int = 8192):
    if stage not in ("prepare", "smoke", "train", "infer", "base"):
        raise ValueError("--stage must be prepare, smoke, train, infer, or base")
    if variant not in ("clean", "distractor") or eval_split not in ("val", "test"):
        raise ValueError("Use --variant clean/distractor and --eval-split val/test")
    if precision not in ("bf16", "fp16") or min(questions, responses, max_new_tokens) < 1:
        raise ValueError("Use bf16/fp16 and positive question/response/token counts")
    if context_tokens <= max_new_tokens or image_tokens < 128:
        raise ValueError("Context must exceed the generation budget; image tokens must be >=128")
    if resume and (stage not in ("train", "smoke") or not re.fullmatch(r"checkpoint-\d+", resume)):
        raise ValueError("--resume requires a training stage and a checkpoint-N folder name")
    if stage == "smoke" and eval_split != "val":
        raise ValueError("The smoke run uses validation inputs")
    if stage == "prepare":
        print(prepare.remote())
        return
    if stage == "infer" and not name:
        raise ValueError("Use --name to identify the already-trained run")
    name = name or f"{model.rsplit('/', 1)[-1]}_{variant}_{stage}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("--name must be a simple folder name, without slashes")
    print(experiment.remote(stage, name, variant, model, precision, context_tokens, image_tokens,
                            resume, eval_split, questions, responses, max_new_tokens))
