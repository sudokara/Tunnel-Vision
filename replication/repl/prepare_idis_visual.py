"""Build question JSONL for Idis-perception's visual distractors (aligned / conflicting / irrelevant),
from the authors' official pre-built release (repl/download_idis_visual.py).

Confirmed real layout (not guessed from the README):
  <visual-root>/<class_dir>/<count:1-4>/<aligned|conflicting|irrelevant>/<stem>.png

<class_dir> is the same "00_dog", "01_bird", ... naming as ImageNet-9's original/val (same
class_from_dir/short_name mapping prepare_imagenet9.py already uses), and <stem> is the same
ImageNet-style image id as the original images -- these are the same 450-per-class base images,
each with a Gemini-edited distractor object composited in.

Output: <questions-dir>/perception_visual.jsonl, one row per image, with the same base schema as
perception_original.jsonl / perception_typographic.jsonl (question_id, image, label, condition,
objects) plus "semantic" (aligned/conflicting/irrelevant) and "distractor_count" (1-4) -- run_vllm.py
and score.py need no changes to run inference on these; score.py's groups_for() gets a small addition
to break results out by semantic/count the same way it already does for typographic's overlay_class.

Usage:
  python -m repl.prepare_idis_visual --visual-root data/idis_perception_visual/Idis-perception/visual_distractor \\
      --questions-dir data/questions
  python -m repl.prepare_idis_visual --visual-root ... --questions-dir ... --counts 1,2 --semantics aligned,conflicting
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE.parent / "third_party" / "idis_official" / "idis_perception" / "build"
sys.path.insert(0, str(BUILD_DIR))
from objects import class_from_dir, short_name  # noqa: E402

ALL_COUNTS = ["1", "2", "3", "4"]
ALL_SEMANTICS = ["aligned", "conflicting", "irrelevant"]
IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows):>6} rows -> {path}")


def build(visual_root, questions_dir, counts=None, semantics=None, per_class=0, seed=0):
    """Write perception_visual.jsonl. Callable directly (no subprocess needed) -- pure filesystem
    walk, nothing here needs a GPU or network."""
    visual_root, questions_dir = Path(visual_root), Path(questions_dir)
    if not visual_root.is_dir():
        raise SystemExit(f"{visual_root} not found -- run `python -m repl.download_idis_visual` first")
    counts = counts or ALL_COUNTS
    semantics = semantics or ALL_SEMANTICS
    rng = random.Random(seed)

    rows = []
    class_dirs = sorted(p for p in visual_root.iterdir() if p.is_dir())
    if not class_dirs:
        raise SystemExit(f"no class directories under {visual_root}")
    for cls_dir in class_dirs:
        label = short_name(class_from_dir(cls_dir.name))
        # subsample per class, not per (class, count, semantic): keeps the same base images across
        # every count/semantic for that class, so results stay comparable to original/typographic.
        base_stems = None
        for count in counts:
            for semantic in semantics:
                img_dir = cls_dir / count / semantic
                if not img_dir.is_dir():
                    continue
                imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
                if base_stems is None and per_class:
                    base_stems = {p.stem for p in rng.sample(imgs, min(per_class, len(imgs)))}
                if per_class:
                    imgs = [p for p in imgs if p.stem in base_stems]
                for p in imgs:
                    rows.append({
                        "question_id": f"{label}/{p.stem}/{semantic}/n{count}",
                        "image": str(p.relative_to(visual_root.parent)),
                        "label": label,
                        "condition": "visual",
                        "semantic": semantic,
                        "distractor_count": int(count),
                        "objects": int(count),
                    })
    write_jsonl(questions_dir / "perception_visual.jsonl", rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visual-root", required=True,
                    help="the visual_distractor/ dir itself (not its parent) -- see download_idis_visual.py")
    ap.add_argument("--questions-dir", required=True)
    ap.add_argument("--counts", default=None, help="comma list from 1,2,3,4 -- default: whatever's present")
    ap.add_argument("--semantics", default=None,
                    help="comma list from aligned,conflicting,irrelevant -- default: whatever's present")
    ap.add_argument("--per-class", type=int, default=0,
                    help="subsample K base images per class, shared across all count/semantic combos "
                         "(0 = all 450)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    counts = args.counts.split(",") if args.counts else None
    semantics = args.semantics.split(",") if args.semantics else None
    build(args.visual_root, args.questions_dir, counts, semantics, args.per_class, args.seed)


if __name__ == "__main__":
    main()
