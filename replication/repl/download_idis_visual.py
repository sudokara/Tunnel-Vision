#!/usr/bin/env python3
"""Download Idis-perception's visual-distractor images: the authors' official pre-built release,
huggingface.co/datasets/Vail-2000/Idis (MIT). This is the Gemini-edited aligned/conflicting/irrelevant
distractor images -- previously thought unreleased based on a stale TODO in the authors' data/ README,
but the top-level README links this HF dataset directly.

Full repo is 109,014 rows / 75.4GB across Idis-perception + Idis-math; this only pulls
Idis-perception/visual_distractor/, and --counts/--semantics/--classes narrow it further, since you
very likely don't want all of it. Layout (confirmed against the real repo, not guessed from the README):

  Idis-perception/visual_distractor/<class_dir>/<count:1-4>/<aligned|conflicting|irrelevant>/<stem>.png

<class_dir> is the same "00_dog", "01_bird", ... naming as ImageNet-9's original/val, and <stem> is the
same ImageNet-style image id -- these are the same base images as prepare_imagenet9.py's "original"
condition, just with a distractor object composited in.

Usage:
  python -m repl.download_idis_visual --data data/idis_perception_visual \\
      --counts 1,2 --semantics aligned,conflicting   # a narrower slice, still real images
  python -m repl.download_idis_visual --data data/idis_perception_visual --classes 00_dog,01_bird
"""
import argparse
from pathlib import Path

ALL_COUNTS = ["1", "2", "3", "4"]
ALL_SEMANTICS = ["aligned", "conflicting", "irrelevant"]
REPO_ID = "Vail-2000/Idis"


def download(data: Path, classes=None, counts=None, semantics=None):
    """Fetch the requested slice of Idis-perception/visual_distractor/ into `data`. Callable directly
    (no subprocess needed)."""
    from huggingface_hub import snapshot_download

    counts = counts or ALL_COUNTS
    semantics = semantics or ALL_SEMANTICS
    class_glob = classes if classes else ["*"]

    patterns = [f"Idis-perception/visual_distractor/{c}/{n}/{s}/*"
                for c in class_glob for n in counts for s in semantics]
    print(f"fetching {len(patterns)} (class, count, semantic) slices from {REPO_ID}...")
    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=patterns, local_dir=str(data))

    root = Path(path) / "Idis-perception" / "visual_distractor"
    n_images = sum(1 for _ in root.rglob("*.png")) if root.is_dir() else 0
    print(f"downloaded {n_images} images under {root}")
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/idis_perception_visual", help="output directory")
    ap.add_argument("--classes", default=None,
                    help="comma list of class dirs (e.g. 00_dog,01_bird) -- default: all 9")
    ap.add_argument("--counts", default=None, help="comma list from 1,2,3,4 -- default: all 4")
    ap.add_argument("--semantics", default=None,
                    help="comma list from aligned,conflicting,irrelevant -- default: all 3")
    args = ap.parse_args()
    classes = args.classes.split(",") if args.classes else None
    counts = args.counts.split(",") if args.counts else None
    semantics = args.semantics.split(",") if args.semantics else None
    download(Path(args.data), classes, counts, semantics)


if __name__ == "__main__":
    main()
