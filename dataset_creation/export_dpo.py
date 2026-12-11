"""Export human-approved DPO pairs after responses have been generated and reviewed locally."""
import argparse
import json
from pathlib import Path

from tunnel_vision.common import digest, exclusive_lock, read_jsonl, write_json, write_jsonl
from tunnel_vision.parsing import parse_final


def export(dataset_dir, reviews, output_dir):
    if not reviews.is_file():
        raise ValueError(f"Review file not found: {reviews}")
    metadata = json.loads((dataset_dir / "dataset.json").read_text())
    contexts = {}
    for split in ("train", "val"):
        name = f"{split}_dpo_contexts.jsonl"
        rows = read_jsonl(dataset_dir / name)
        if digest(rows) != metadata["config"]["file_hashes"][name]:
            raise ValueError("DPO context file does not match the frozen dataset")
        contexts.update({r["example_id"]: r for r in rows})
    pairs = {"train": [], "val": []}
    seen = set()
    reviews = read_jsonl(reviews)
    for review in reviews:
        if review.get("approved") is not True:
            continue
        if review.get("example_id") not in contexts:
            raise ValueError("Preference input must be a saved training/validation DPO context, never test")
        row = contexts[review["example_id"]]
        if row["question_id"] in seen:
            raise ValueError("Keep at most one approved preference pair per question")
        if review.get("context_hash") != digest(row):
            raise ValueError("Review must contain context_hash=digest(the exact DPO context record)")
        chosen, rejected = review.get("chosen"), review.get("rejected")
        if not isinstance(chosen, str) or not isinstance(rejected, str) or chosen.strip() == rejected.strip():
            raise ValueError("Chosen/rejected responses must be different nonempty strings")
        a, b = parse_final(chosen), parse_final(rejected)
        if a["parse_errors"] or b["parse_errors"] or set(a["predicted_page_ids"]) != set(row["gold_page_ids"]):
            raise ValueError("Both responses need answer/evidence tags; the preferred response must cite exactly the gold set")
        if not review.get("reason", "").strip():
            raise ValueError("A human approval needs a written reason; correctness is not inferred from formatting")
        target = review.get("preference_target", 1.0)
        if isinstance(target, bool) or target not in (0.5, 1.0):
            raise ValueError("DPO preference_target must be 0.5 (tie) or 1.0 (strict preference)")
        if target == 0.5 and set(b["predicted_page_ids"]) != set(row["gold_page_ids"]):
            raise ValueError("Both responses in a tie must cite exactly the gold set")
        pair = {**row, "chosen": chosen, "rejected": rejected,
                "review_reason": review["reason"], "context_hash": digest(row)}
        if "preference_target" in review:
            pair["preference_target"] = target
        pairs[row["split"]].append(pair)
        seen.add(row["question_id"])
    if not any(pairs.values()):
        raise ValueError("No approved pairs. This exporter does not generate or judge responses.")
    output_dir.mkdir(parents=True, exist_ok=True)
    info = {"dataset_fingerprint": metadata["fingerprint"], "source_reviews_hash": digest(reviews),
            "counts": {split: len(records) for split, records in pairs.items()}}
    with exclusive_lock(output_dir / ".export.lock"):
        path = output_dir / "metadata.json"
        if path.exists() and json.loads(path.read_text()) != info:
            raise ValueError("Preferences changed. Choose a NEW --output-dir.")
        if not path.exists() and any(p.name != ".export.lock" for p in output_dir.iterdir()):
            raise ValueError("Preference output directory is not empty")
        write_json(path, info)
        for split, records in pairs.items():
            write_jsonl(output_dir / f"{split}.jsonl", records)
    print(f"Exported {len(pairs['train'])} training and {len(pairs['val'])} validation pairs to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.dataset_dir, args.reviews, args.output_dir)


if __name__ == "__main__":
    main()
