"""Build a code-only ZIP for Colab upload or Delta transfer; exclude data, weights and secrets."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
output = root / "output/tunnel-vision-code.zip"
output.parent.mkdir(exist_ok=True)
files = [root / name for name in ["README.md", "TRAINING.md", ".gitignore", "requirements.txt",
    "requirements-judge.txt", "requirements-training.txt", "run_experiment.sh", "run_in_colab.ipynb"]]
for directory in ["tunnel_vision", "scripts", "tests", "third_party", "dataset_creation", "training"]:
    files.extend(p for p in (root / directory).rglob("*") if p.is_file()
                 and not {"__pycache__", ".pytest_cache"}.intersection(p.parts)
                 and p.name not in [".env", ".DS_Store"] and not p.name.startswith(".env.")
                 and p.suffix not in [".pyc", ".pyo"])
with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
    for file in sorted(files):
        archive.write(file, Path("Tunnel-Vision") / file.relative_to(root))
print(output)
