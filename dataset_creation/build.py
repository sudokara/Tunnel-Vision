"""Build clean/noisy UniDoc-Bench manifests; optionally download and verify their images."""
import argparse
import json
import random
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from tunnel_vision import DATASET_ID, DATASET_REVISION
from tunnel_vision.common import digest, exclusive_lock, read_jsonl, write_json, write_jsonl
from tunnel_vision.prepare import balanced_order, download_images, image_identity, load_qa

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ("beginning", "middle", "end")


def document_key(document_id):
    # The same numbered PDF is duplicated under different domain folders.
    return document_id.rsplit("/", 1)[-1]


@cache
def page_key(path):
    doc, number, _ = image_identity(path)
    return document_key(doc), number


def reserve_old_documents(rows, extra_file=None):
    # Preserve the original sampler's entire held-out 200-question pool, not just completed runs.
    reserved = {d for q in balanced_order(rows, 42)[:200] for d in q["source_document_ids"]}
    for path in (ROOT / "results").glob("*/manifest.jsonl"):
        reserved.update(d for q in read_jsonl(path) for d in q["source_document_ids"])
    for path in [ROOT / "data/unidoc/held_out_documents.json", extra_file]:
        if path is not None and Path(path).is_file():
            reserved.update(json.loads(Path(path).read_text())["documents"])
        elif path == extra_file and extra_file is not None:
            raise ValueError(f"Held-out document file not found: {extra_file}")
    keys = {document_key(d) for d in reserved}
    return reserved | {d for q in rows for d in q["source_document_ids"] if document_key(d) in keys}


def split_questions(rows, sizes, reserved, seed):
    eligible, excluded = [], []
    reserved_keys = {document_key(d) for d in reserved}
    for q in rows:
        docs = q["source_document_ids"]
        if len(docs) != 1:
            raise ValueError("This builder expects the release's single-source-document questions")
        for path in q["longdoc_image_paths"]:
            if image_identity(path)[0] != docs[0]:
                raise ValueError("Document page list contains a different source document")
        reason = None
        if document_key(docs[0]) in reserved_keys:
            reason = "previously held-out document"
        elif len(set(q["longdoc_image_paths"]) - set(q["gold_image_paths"])) < 4:
            reason = "fewer than four non-gold pages"
        if reason:
            excluded.append({"question_id": q["question_id"], "reason": reason})
        else:
            eligible.append(q)
    splits = {}
    remaining = eligible
    # Keep document groups together before choosing questions, rather than wasting
    # most of a document by sampling one held-out question and discarding its siblings.
    for split in ("test", "val", "train"):
        if len(remaining) < sizes[split]:
            raise ValueError(f"Only {len(remaining)} eligible {split} questions remain; requested {sizes[split]}. "
                             "Reduce split sizes; previous evaluation documents will not be reused.")
        groups = defaultdict(list)
        for q in balanced_order(remaining, seed):
            groups[document_key(q["source_document_ids"][0])].append(q)
        selected, used_docs = [], set()
        for doc, group in groups.items():
            if len(selected) == sizes[split]:
                break
            selected.extend(group[:sizes[split] - len(selected)])
            used_docs.add(doc)
        if len(used_docs) < 2:
            raise ValueError(f"{split} needs at least two source documents for in-split random distractors")
        splits[split] = [{**q, "split": split, "source_document_keys": [document_key(d) for d in q["source_document_ids"]]}
                         for q in balanced_order(selected, seed)]
        remaining = [q for q in remaining if document_key(q["source_document_ids"][0]) not in used_docs]
    return splits, excluded


def page_pool(questions):
    pages = {}
    for path in sorted({p for q in questions for p in q["longdoc_image_paths"]}):
        pages.setdefault(page_key(path), path)
    return list(pages.values())


def distractors(q, pool, seed):
    doc = document_key(q["source_document_ids"][0])
    candidates = [p for p in pool if page_key(p)[0] != doc]
    if len(candidates) < 4:
        raise ValueError("Need four random donor pages from other documents in the same split")
    rng = random.Random(digest([seed, q["question_id"]]))
    random_pages = rng.sample(candidates, 4)
    gold_numbers = [image_identity(p)[1] for p in q["gold_image_paths"]]
    nearby = sorted(set(q["longdoc_image_paths"]) - set(q["gold_image_paths"]),
                    key=lambda p: (min(abs(image_identity(p)[1] - n) for n in gold_numbers), p))
    return {"random": random_pages, "nearby": nearby[:4]}


def context(q, added=(), kind="clean", position="gold_only"):
    gold = q["gold_image_paths"]
    added = list(added)
    if len({page_key(p) for p in added}) != len(added) or {page_key(p) for p in added} & {page_key(p) for p in gold}:
        raise ValueError("Distractors must be unique and non-gold")
    if added and (position not in POSITIONS or position == "middle" and len(added) < 2):
        raise ValueError("Invalid gold position; middle requires at least two distractors")
    roles = [kind] * len(added)
    if position in ("beginning", "gold_only"):
        before = 0
    elif position == "middle":
        before = len(added) // 2
    else:
        before = len(added)
    paths = added[:before] + gold + added[before:]
    variant = "clean" if not added else f"{kind}_{len(added)}_{position}"
    row = {k: v for k, v in q.items() if k != "longdoc_image_paths"}
    return {**row, "example_id": f"{q['question_id']}__{variant}", "variant_id": variant,
            "context_image_paths": paths, "context_page_ids": [image_identity(p)[2] for p in paths],
            "page_roles": roles[:before] + ["gold"] * len(gold) + roles[before:],
            "context_document_ids": sorted({image_identity(p)[0] for p in paths}),
            "context_document_keys": sorted({page_key(p)[0] for p in paths}),
            "distractor_type": kind, "num_distractors": len(added), "gold_position": position,
            "gold_page_indices": list(range(before, before + len(gold))),
            "distractor_verification": "annotation_only" if added else "not_applicable",
            "target": f"<answer>{q['gold_answer']}</answer>\n<evidence>{json.dumps(q['gold_page_ids'])}</evidence>"}


def make_manifests(splits, seed):
    files = {"questions.jsonl": [q for split in ("train", "val", "test") for q in splits[split]]}
    for split, questions in splits.items():
        if split == "train":
            # Avoid coupling the alternating type assignments to the domain ordering.
            questions = random.Random(seed).sample(questions, len(questions))
        pool = page_pool(questions)
        rows = []
        for i, q in enumerate(questions):
            rows.append(context(q))
            candidates = distractors(q, pool, seed)
            if split == "train":
                for j, count in enumerate((1, 2, 4)):
                    kind = ("random", "nearby")[(i + j) % 2]
                    positions = ("beginning", "end") if count == 1 else POSITIONS
                    position = positions[(i // 2 + j) % len(positions)]
                    rows.append(context(q, candidates[kind][:count], kind, position))
            else:
                for count in (1, 2, 4):
                    rows.append(context(q, candidates["random"][:count], "random", "beginning"))
                rows.append(context(q, candidates["nearby"][:2], "nearby", "beginning"))
                for kind in ("random", "nearby"):
                    for position in ("middle", "end"):
                        rows.append(context(q, candidates[kind][:2], kind, position))
        if split == "train":
            files["train_distractor_sft.jsonl"] = rows
            files["train_clean_sft.jsonl"] = [
                {**r, "example_id": f"{r['example_id']}__repeat_{repeat}", "repeat_index": repeat}
                for r in rows if r["num_distractors"] == 0 for repeat in range(4)]
        else:
            files[f"{split}.jsonl"] = rows
        if split in ("train", "val"):
            files[f"{split}_dpo_contexts.jsonl"] = [r for r in rows if r["num_distractors"]]
        if split == "val":
            files["val_select.jsonl"] = [r for r in rows if r["variant_id"] in
                                         ("clean", "random_2_middle", "nearby_2_middle")]
    return files


def build(args):
    if min(args.train, args.val, args.test, args.workers) < 1:
        raise ValueError("Split sizes and worker count must be positive")
    rows = load_qa(args.data_root, DATASET_REVISION, args.qa_dir)
    reserved = reserve_old_documents(rows, args.exclude_documents)
    sizes = {"train": args.train, "val": args.val, "test": args.test}
    splits, excluded = split_questions(rows, sizes, reserved, args.seed)
    files = make_manifests(splits, args.seed)
    files["excluded_questions.jsonl"] = excluded
    documents = {split: sorted({d for q in qs for d in q["source_document_ids"]}) for split, qs in splits.items()}
    if any({document_key(d) for d in documents[a]} & {document_key(d) for d in documents[b]}
           for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Source documents overlap between splits")
    hashes = {name: digest(records) for name, records in files.items()}
    paths = sorted({p for records in files.values() for r in records for p in r.get("context_image_paths", [])})
    config = {"dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION, "seed": args.seed,
              "sizes": sizes, "source_hash": digest(rows), "reserved_documents": sorted(reserved),
              "file_hashes": hashes, "builder_version": 2}
    metadata = {"fingerprint": digest(config), "config": config,
                "source_questions": len(rows), "source_documents": len({document_key(d) for q in rows for d in q['source_document_ids']}),
                "splits": {split: {"questions": len(qs), "documents": len({document_key(d) for d in documents[split]}),
                                    "domains": dict(Counter(q["domain"] for q in qs)),
                                    "modalities": dict(Counter(q["answer_type"] for q in qs))} for split, qs in splits.items()},
                "records": {name: len(records) for name, records in files.items()},
                "required_images": len(paths)}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".build.lock"):
        path = output / "dataset.json"
        if path.exists() and json.loads(path.read_text())["fingerprint"] != metadata["fingerprint"]:
            raise ValueError("Dataset configuration/content changed. Choose a NEW --output-dir.")
        if not path.exists() and any(p.name != ".build.lock" for p in output.iterdir()):
            raise ValueError("Output directory is not empty; choose a new dataset directory")
        for name, expected in hashes.items():
            existing = output / name
            if existing.exists() and digest(read_jsonl(existing)) != expected:
                raise ValueError(f"{name} was edited; refusing to overwrite it.")
        write_json(path, metadata)
        write_json(output / "split_documents.json", documents)
        for name, records in files.items():
            write_jsonl(output / name, records)
        if args.download_images:
            write_json(output / "image_verification.json", {"status": "in_progress", "dataset_fingerprint": metadata["fingerprint"]})
            count = download_images(paths, args.data_root, args.workers)
            write_json(output / "image_verification.json", {"status": "complete", "images": count,
                        "data_root": str(args.data_root.resolve()), "dataset_fingerprint": metadata["fingerprint"]})
    print(json.dumps({"output_dir": str(output), "splits": metadata["splits"], "records": metadata["records"],
                      "required_images": metadata["required_images"], "images_checked_this_run": args.download_images}, indent=2))
    if not args.download_images:
        print("Metadata only. Rerun with --download-images before training/evaluation. No model calls were made.")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/unidoc_source")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/unidoc_v2")
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--val", type=int, default=96)
    parser.add_argument("--test", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qa-dir", type=Path, help="Directory containing the eight already-downloaded Parquet files")
    parser.add_argument("--exclude-documents", type=Path, help="Extra previous held_out_documents.json, e.g. copied from Delta")
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
