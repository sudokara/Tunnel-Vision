"""Rebuild the frozen evaluation dataset from the pinned release; no model calls."""
import argparse
import json
from pathlib import Path

from tunnel_vision import DATASET_ID, DATASET_REVISION
from tunnel_vision.common import digest, exclusive_lock, read_jsonl, write_json, write_jsonl
from tunnel_vision.prepare import download_images, image_identity, load_qa
from tunnel_vision.runtime import load_rows


def verify_panel(panel, source):
    by_id = {q["question_id"]: q for q in source}
    release_pages = {p for q in source for p in q["longdoc_image_paths"]}
    for row in panel:
        if row.get("split") != "test" or row.get("dataset_revision") != DATASET_REVISION:
            raise ValueError("Only the frozen pinned test panel is supported")
        q = by_id[row["question_id"]]
        for field in ("question", "gold_answer", "gold_image_paths", "gold_page_ids", "source_document_ids", "domain", "answer_type"):
            if row[field] != q[field]:
                raise ValueError(f"Frozen question differs from pinned release: {row['question_id']}/{field}")
        for path, page_id in zip(row["context_image_paths"], row["context_page_ids"]):
            if path not in release_pages or image_identity(path)[2] != page_id:
                raise ValueError(f"Invalid supplied page: {path}")


def select_panel(rows, questions, conditions):
    if questions < 1 or not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Use a positive question count and unique nonempty conditions")
    ids = list(dict.fromkeys(r["question_id"] for r in rows))
    if questions > len(ids):
        raise ValueError(f"Frozen panel contains only {len(ids)} questions")
    selected = [r for r in rows if r["question_id"] in ids[:questions] and r["variant_id"] in conditions]
    if len(selected) != questions * len(conditions):
        raise ValueError("Each selected question must have every requested condition")
    return selected


def prepare(data_root, output, frozen):
    rows = load_rows(frozen, "test")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".prepare.lock"):
        expected = {"dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION, "manifest_hash": digest(rows)}
        state = output / "dataset.json"
        if state.exists() and json.loads(state.read_text())["config"] != expected:
            raise ValueError("Prepared dataset changed; use a new Volume or data directory")
        if state.exists() and json.loads(state.read_text()).get("status") == "complete":
            if digest(load_rows(output / "test_manifest.jsonl", "test")) != expected["manifest_hash"]:
                raise ValueError("Prepared manifest was modified")
            if all((data_root / p).is_file() for r in rows for p in r["context_image_paths"]):
                print("Prepared evaluation dataset exists; reusing it without downloading.", flush=True)
                return
        verify_panel(rows, load_qa(data_root, DATASET_REVISION))
        write_json(state, {"config": expected, "status": "in_progress"})
        write_jsonl(output / "test_manifest.jsonl", rows)
        paths = sorted({p for r in rows for p in r["context_image_paths"]})
        download_images(paths, data_root, workers=4)
        write_json(state, {"config": expected, "status": "complete", "questions": len({r['question_id'] for r in rows}),
                           "contexts": len(rows), "images": len(paths)})
        print(f"Prepared {len(paths)} images and {len(rows)} frozen contexts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=Path("testing/test_manifest.jsonl"))
    args = parser.parse_args()
    prepare(args.data_root, args.output_dir, args.frozen)
