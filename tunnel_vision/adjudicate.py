"""Apply explicitly filled human labels from an exported audit JSONL, preserving raw LLM judgments."""
import argparse
from pathlib import Path

from .common import append_jsonl, digest, example_id, exclusive_lock, latest_records, read_jsonl, utc_now


def adjudicate(run_dir, audit_file):
    root = Path(run_dir)
    predictions = latest_records(root / "predictions.jsonl")
    with exclusive_lock(root / ".judge.lock"):
        output = root / "human_judgments.jsonl"
        existing = latest_records(output)
        for item in read_jsonl(audit_file):
            if item.get("human_correct") is None and item.get("human_coverage") is None:
                continue
            key = (example_id(item), item["sample_id"])
            prediction = predictions.get(key)
            if prediction is None or item["judge"]["prediction_hash"] != digest(prediction):
                raise ValueError(f"Audit is stale or does not match this run: {key}")
            coverage = item["human_coverage"]
            if type(item["human_correct"]) is not bool or not isinstance(coverage, list) or len(coverage) != len(item["judge"]["claims"]) or any(type(v) is not bool for v in coverage):
                raise ValueError(f"Fill both human_correct and one boolean per claim: {key}")
            if item["human_correct"] and not all(coverage):
                raise ValueError(f"Correct label contradicts incomplete coverage: {key}")
            record = {"question_id": item["question_id"], "sample_id": key[1], "prediction_hash": digest(prediction),
                "correct": item["human_correct"], "coverage": coverage,
                "completeness": sum(coverage) / len(coverage), "needs_review": False,
                "source": "human", "explanation": item.get("human_notes", "")}
            if "example_id" in item:
                record["example_id"] = item["example_id"]
            if existing.get(key) and all(existing[key].get(k) == v for k, v in record.items()):
                continue
            append_jsonl(output, {**record, "created_at": utc_now()})
            print(f"Saved human adjudication for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--audit-file", required=True)
    args = parser.parse_args()
    adjudicate(args.run_dir, args.audit_file)


if __name__ == "__main__":
    main()
