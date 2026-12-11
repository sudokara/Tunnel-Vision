"""Ad-hoc Modal launcher: build the dataset straight into the raynab volume.

Not part of the repo's documented workflow (TRAINING.md assumes Delta/local).
Run with: .venv-modal/bin/modal run modal_dataset_build.py
"""
import modal

app = modal.App("tunnel-vision-dataset")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow>=14,<24", "huggingface-hub>=0.26,<2", "Pillow>=10,<12")
    .add_local_dir(
        ".",
        remote_path="/root/tunnel-vision",
        ignore=[".git", ".venv-modal", "__pycache__", "*.pyc", "data", "results",
                "output", ".pytest_cache", ".ipynb_checkpoints", ".cache"],
    )
)

volume = modal.Volume.from_name("tunnel-vision-experiments", create_if_missing=True)


@app.function(image=image, volumes={"/vol": volume}, timeout=3 * 60 * 60, cpu=4)
def build():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "dataset_creation.build",
         "--data-root", "/vol/data/unidoc_source",
         "--output-dir", "/vol/data/unidoc_v2",
         "--train", "800", "--val", "96", "--test", "128",
         "--seed", "42", "--download-images"],
        cwd="/root/tunnel-vision", check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main():
    build.remote()
