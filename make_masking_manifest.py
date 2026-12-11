"""Build page-masking intervention variants (original/sham/mask_gold/mask_distractors/
mask_page_N) from the frozen 32-question test panel. Ported from a teammate's
page_masking/experiment.py::make_variants -- self-contained, no missing dependencies.
Reuses normal, unmodified tunnel_vision.infer for generation; this only builds the input.
"""
from pathlib import Path
from uuid import uuid4

from PIL import Image

from tunnel_vision.common import digest, write_jsonl
from tunnel_vision.runtime import load_rows


def make_variants(rows, data_root):
    root = Path(data_root).resolve()
    variants = []
    for row in rows:
        paths, ids = row["context_image_paths"], row["context_page_ids"]
        gold = [i for i, page_id in enumerate(ids) if page_id in row["gold_page_ids"]]
        donors = [i for i in range(len(ids)) if i not in gold]
        if not donors:
            raise ValueError("Page masking needs at least one distractor page")
        specs = [("original", []), ("sham", []), ("mask_gold", gold), ("mask_distractors", donors)]
        specs += [(f"mask_page_{i}", [i]) for i in range(len(paths)) if [i] not in (gold, donors)]
        for label, masked in specs:
            images = []
            for i, relative in enumerate(paths):
                source = (root / relative).resolve()
                if not source.is_relative_to(root):
                    raise ValueError("Image path escapes data root")
                if i not in masked and label != "sham":
                    images.append(relative)
                    continue
                with Image.open(source) as image:
                    rendered = Image.new("RGB", image.size, "white") if i in masked else image.convert("RGB")
                    key = digest([relative, image.size, "white" if i in masked else "sham"])
                    destination = root / "interventions" / f"{key}.png"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        with Image.open(destination) as existing:
                            if existing.size != rendered.size or existing.convert("RGB").tobytes() != rendered.tobytes():
                                raise ValueError(f"Intervention image was modified: {destination}")
                    else:
                        temporary = destination.with_name(f".{uuid4().hex}.png")
                        try:
                            rendered.save(temporary)
                            temporary.replace(destination)
                        finally:
                            temporary.unlink(missing_ok=True)
                    images.append(str(destination.relative_to(root)))
            gold_paths = [images[ids.index(g)] for g in row["gold_page_ids"]]
            variants.append({**row, "example_id": f"{row['example_id']}__{label}",
                "variant_id": f"{row['variant_id']}__{label}", "parent_variant_id": row["variant_id"],
                "intervention": label, "masked_page_indices": masked, "masked_page_ids": [ids[i] for i in masked],
                "visible_gold_page_ids": [g for g in row["gold_page_ids"] if ids.index(g) not in masked],
                "original_context_image_paths": paths, "original_gold_image_paths": row["gold_image_paths"],
                "context_image_paths": images, "gold_image_paths": gold_paths})
    return variants


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--questions", type=int, default=32)
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    rows = load_rows(args.manifest, "test")
    if args.conditions:
        wanted = set(args.conditions.split(","))
        rows = [r for r in rows if r["variant_id"] in wanted]
    ids = list(dict.fromkeys(r["question_id"] for r in rows))[:args.questions]
    rows = [r for r in rows if r["question_id"] in ids]
    variants = make_variants(rows, args.data_root)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, variants)
    print(f"{len(rows)} base contexts -> {len(variants)} masking variants -> {args.output}")


if __name__ == "__main__":
    main()
