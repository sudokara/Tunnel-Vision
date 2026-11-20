"""Build the Waterbirds question file used by the Idis prompt-strategy experiment (Bae et al., Sec. 6.3 / Table 10).

Input : the official group_DRO release, waterbird_complete95_forest2water2/ (has metadata.csv).
Output: JSONL rows {"question_id", "image", "label", "background", "split"}, the format
        third_party/idis_official/inference/run_perception.py expects.

metadata.csv columns: img_id, img_filename, y (0=landbird, 1=waterbird), split (0/1/2), place (0=land, 1=water).

Which split did the paper use? It never says. Back-solving Table 10
(overall = (1-f)*aligned + f*conflicting) gives a conflicting fraction f of about 0.31 for all
four models. That matches the full 11,788-image dataset (f = 0.317), not the test split
(f = 0.50) or train (f = 0.05). So --splits all is the default; pass --splits test to
also report the standard test split.

Usage:
  python -m repl.prepare_waterbirds --root data/waterbird_complete95_forest2water2 --out data/questions/waterbirds_all.jsonl
  python -m repl.prepare_waterbirds --root ... --splits test --out data/questions/waterbirds_test.jsonl
  python -m repl.prepare_waterbirds --root ... --per-group 250 --out data/questions/waterbirds_pilot.jsonl  # stratified pilot
"""
import argparse
import csv
import json
import os
import random
from collections import Counter

SPLIT_NAMES = {"0": "train", "1": "val", "2": "test"}
LABELS = {"0": "landbird", "1": "waterbird"}
PLACES = {"0": "land", "1": "water"}


def load_rows(root):
    path = os.path.join(root, "metadata.csv")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            yield {
                "question_id": int(r["img_id"]),
                "image": r["img_filename"],          # relative to --root, which becomes --image-root at inference
                "label": LABELS[r["y"]],
                "background": PLACES[r["place"]],
                "split": SPLIT_NAMES[r["split"]],
            }


def build(root, out, splits="all", per_group=0, seed=0, check_images=False):
    """Write the question JSONL and return the rows written. Callable directly (no subprocess needed)."""
    rows = list(load_rows(root))
    if splits != "all":
        keep = {s.strip() for s in splits.split(",")}
        rows = [r for r in rows if r["split"] in keep]

    if per_group:
        rng = random.Random(seed)
        groups = {}
        for r in rows:
            groups.setdefault((r["label"], r["background"]), []).append(r)
        rows = []
        for key in sorted(groups):
            g = groups[key]
            rng.shuffle(g)
            rows.extend(g[:per_group])
        rows.sort(key=lambda r: r["question_id"])

    if check_images:
        missing = [r["image"] for r in rows if not os.path.exists(os.path.join(root, r["image"]))]
        if missing:
            raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]}")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    cnt = Counter((r["label"], r["background"]) for r in rows)
    conflicting = cnt[("landbird", "water")] + cnt[("waterbird", "land")]
    print(f"wrote {len(rows)} rows to {out}")
    for k in sorted(cnt):
        print(f"  {k[0]:>9} on {k[1]:<5}: {cnt[k]}")
    if rows:
        print(f"  conflicting fraction: {conflicting / len(rows):.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="waterbird_complete95_forest2water2 directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="all", help="'all' or a comma list of train,val,test")
    ap.add_argument("--per-group", type=int, default=0,
                    help="stratified subsample: at most K images per (label, background) group (0 = everything)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-images", action="store_true", help="fail if an image file is missing")
    args = ap.parse_args()
    build(args.root, args.out, args.splits, args.per_group, args.seed, args.check_images)


if __name__ == "__main__":
    main()
