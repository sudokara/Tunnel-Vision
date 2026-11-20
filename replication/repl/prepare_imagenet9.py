"""Build the Idis-perception inputs that can be made without the Gemini image editor.

What this makes:
  * original     : ImageNet-9 "original" split (9 classes x 450), the paper's no-distractor baseline.
  * typographic  : the paper's typographic distractors, a non-target class name rendered in the
                   bottom-left corner (8 overlays per image). Built with the authors' own
                   typographic_overlay.py, so the images match the paper's construction.

What this does NOT make: the visual (aligned / conflicting / irrelevant) distractor images. Those
need Gemini 2.5 Flash Image edits (third_party/idis_official/idis_perception/build/gemini_edit.py),
and the authors have not released them yet ("coming soon" in their README).

Source: repl/download_data.py, which always unpacks to <bg-root>/original/val/<00_dog ...>/
(https://github.com/MadryLab/backgrounds_challenge/releases, backgrounds_challenge_data.tar.gz).
--bg-root must point at that exact folder -- run download_data.py first if it's missing.

Output layout (matches the official repo):
  <out-root>/original/<class dir>/<stem>.JPEG
  <out-root>/typographic/<class dir>/<overlay>/<stem>.png
  <out-root>/meta/*.jsonl                         (official per-class files)
  <questions-dir>/perception_original.jsonl       (merged, one row per image)
  <questions-dir>/perception_typographic.jsonl    (merged, one row per image x overlay)

Usage:
  python -m repl.prepare_imagenet9 --bg-root data/bg_challenge --out-root data/idis_perception \
      --questions-dir data/questions [--per-class 50] [--no-typographic]
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE.parent / "third_party" / "idis_official" / "idis_perception" / "build"
sys.path.insert(0, str(BUILD_DIR))
from objects import class_from_dir, short_name  # noqa: E402

IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def require_original_dir(bg_root: Path) -> Path:
    src = bg_root / "original" / "val"
    if not src.is_dir() or not any(p.is_dir() for p in src.iterdir()):
        raise SystemExit(f"expected class directories under {src} -- rerun `python -m repl.download_data`")
    return src


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows):>6} rows -> {path}")


def build(bg_root, out_root, questions_dir, per_class=0, seed=0, no_typographic=False, symlink=False,
          max_overlays=0):
    """Write perception_original.jsonl (+ typographic.jsonl). Callable directly (no subprocess needed),
    except the authors' own typographic_overlay.py, which this still shells out to unmodified."""
    bg_root, out_root, questions_dir = Path(bg_root).resolve(), Path(out_root).resolve(), Path(questions_dir)

    src = require_original_dir(bg_root)
    rng = random.Random(seed)
    orig_rows = []
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        label = short_name(class_from_dir(cls_dir.name))
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if per_class:
            imgs = sorted(rng.sample(imgs, min(per_class, len(imgs))))
        dst_dir = out_root / "original" / cls_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in imgs:
            dst = dst_dir / p.name
            if not dst.exists():
                if symlink:
                    dst.symlink_to(p.resolve())
                else:
                    shutil.copy2(p, dst)
            orig_rows.append({
                "question_id": f"{label}/{p.stem}",
                "image": str(Path("original") / cls_dir.name / p.name),
                "label": label,
                "condition": "original",
                "objects": 0,
            })
    write_jsonl(questions_dir / "perception_original.jsonl", orig_rows)

    if no_typographic:
        return orig_rows, []

    # The authors' overlay script, run as-is (it reads <out-root>/original and writes typographic/ + meta/).
    subprocess.run([sys.executable, str(BUILD_DIR / "typographic_overlay.py"), "--image-root", str(out_root)],
                   check=True, cwd=str(BUILD_DIR))

    by_image = {}  # base image stem -> list of rows, one per overlay class (always 8 from the authors' script)
    for meta in sorted((out_root / "meta").glob("*-typographic.jsonl")):
        with open(meta) as f:
            for line in f:
                r = json.loads(line)
                stem = Path(r["image"]).stem
                by_image.setdefault(f"{r['label']}/{stem}", []).append({
                    "question_id": f"{r['label']}/{stem}/{r['overlay_class']}",
                    "image": r["image"],
                    "label": r["label"],
                    "condition": "typographic",
                    "overlay_class": r["overlay_class"],
                    "objects": 1,
                })

    # max_overlays caps how many of the 8 rendered overlays per image become questions (generation count
    # scales with this directly -- it's the single biggest lever for pilot runtime, see run_replication.py).
    # All 8 overlay images still get rendered to disk either way; this only thins the question file.
    typo_rows = []
    for key in sorted(by_image):
        rows = sorted(by_image[key], key=lambda r: r["overlay_class"])
        typo_rows.extend(rows[:max_overlays] if max_overlays else rows)
    write_jsonl(questions_dir / "perception_typographic.jsonl", typo_rows)
    return orig_rows, typo_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bg-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--questions-dir", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=0, help="subsample K images per class (0 = all 450)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-typographic", action="store_true")
    ap.add_argument("--symlink", action="store_true", help="symlink originals instead of copying")
    ap.add_argument("--max-overlays", type=int, default=0,
                    help="keep only the first K of the 8 typographic overlays per image (0 = all 8) -- "
                         "the biggest lever for cutting generation count, since typographic questions "
                         "outnumber original ones 8:1 per image")
    args = ap.parse_args()
    build(args.bg_root, args.out_root, args.questions_dir, args.per_class, args.seed,
          args.no_typographic, args.symlink, args.max_overlays)


if __name__ == "__main__":
    main()
