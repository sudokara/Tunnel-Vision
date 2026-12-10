"""Compute local metrics and tables. Does NOT invoke Codex, Gemini, or any judge."""
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .common import digest, example_id, latest_records, read_jsonl, write_json, write_jsonl


def evidence_scores(predicted, gold):
    predicted, gold = set(predicted), set(gold)
    overlap = len(predicted & gold)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(gold) if gold else 0.0
    return {"evidence_exact": float(predicted == gold), "evidence_precision": precision,
            "evidence_recall": recall,
            "evidence_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def average(values):
    return statistics.mean(values) if values else None


def bootstrap_document_ci(questions, field, repetitions=1000):
    if not questions or any(q[field] is None for q in questions):
        return None
    groups = defaultdict(list)
    for q in questions:
        # Current release: each question has one source document. A joined key also
        # keeps future multi-document questions together, without pretending to be independent draws.
        groups[tuple(q.get("source_document_keys", [d.rsplit("/", 1)[-1] for d in q["source_document_ids"]]))].append(q[field])
    docs = list(groups)
    if len(docs) < 2:
        return None
    rng = random.Random(42)
    estimates = []
    for _ in range(repetitions):
        samples = [value for doc in rng.choices(docs, k=len(docs)) for value in groups[doc]]
        estimates.append(statistics.mean(samples))
    estimates.sort()
    return [estimates[int(0.025 * repetitions)], estimates[min(int(0.975 * repetitions), repetitions - 1)]]


def summarize(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    manifest = read_jsonl(run_dir / "manifest.jsonl")
    if digest(manifest) != meta["config"]["manifest_hash"]:
        raise ValueError("Saved manifest does not match the run configuration")
    predictions = latest_records(run_dir / "predictions.jsonl")
    judgments = latest_records(run_dir / "judgments.jsonl")
    human = latest_records(run_dir / "human_judgments.jsonl")
    for key, item in human.items():
        if key in predictions and item.get("prediction_hash") == digest(predictions[key]):
            judgments[key] = item
    response_rows, question_rows = [], []
    for q in manifest:
        responses = []
        for sample_id in range(meta["config"]["responses"]):
            p = predictions.get((example_id(q), sample_id))
            record = {"question_id": q["question_id"], "example_id": example_id(q), "sample_id": sample_id,
                      "status": p["status"] if p else "pending", "correctness": None,
                      "completeness": None, "reasoning_tokens": None, "total_output_tokens": None,
                      "generation_seconds": None, "truncated": None, "judge_status": "pending",
                      "distractor_cited": None, "invalid_cited": None}
            evidence = {key: None for key in evidence_scores([], q["gold_page_ids"])}
            if p:
                if p["run_fingerprint"] != meta["run_fingerprint"]:
                    raise ValueError("Prediction fingerprint mismatch")
                if p["status"] == "ok":
                    cited = set(p.get("predicted_page_ids", []))
                    supplied = set(q.get("context_page_ids", q["gold_page_ids"]))
                    evidence = evidence_scores(cited, q["gold_page_ids"])
                    record.update(distractor_cited=float(bool(cited & (supplied - set(q["gold_page_ids"])))),
                                  invalid_cited=float(bool(cited - supplied)))
                else:
                    record["judge_status"] = "inference_error"
                if p["status"] == "ok" and not p.get("final_answer"):
                    record.update(correctness=0.0, completeness=0.0, judge_status="not_needed")
                j = judgments.get((example_id(q), sample_id))
                if j and j.get("prediction_hash") == digest(p):
                    record["judge_status"] = "review" if j["needs_review"] else "complete"
                    if not j["needs_review"]:
                        record.update(correctness=float(j["correct"]), completeness=j["completeness"])
                if p["status"] == "ok":
                    record.update(reasoning_tokens=p.get("reasoning_tokens"),
                        total_output_tokens=p["total_output_tokens"],
                        generation_seconds=p["generation_seconds"], truncated=p["finish_reason"] == "length")
            record.update(evidence)
            responses.append(record)
            response_rows.append(record)
        qr = {"question_id": q["question_id"], "example_id": example_id(q),
              "variant_id": q.get("variant_id", "clean"), "num_distractors": q.get("num_distractors", 0),
              "distractor_type": q.get("distractor_type", "clean"), "gold_position": q.get("gold_position", "gold_only"),
              "domain": q["domain"], "answer_type": q["answer_type"],
              "question_type": q["question_type"], "gold_pages": len(q["gold_page_ids"]),
              "source_document_ids": q["source_document_ids"],
              "source_document_keys": q.get("source_document_keys", [d.rsplit("/", 1)[-1] for d in q["source_document_ids"]])}
        for field in ["correctness", "completeness", "evidence_exact", "evidence_precision", "evidence_recall", "evidence_f1",
                      "distractor_cited", "invalid_cited", "reasoning_tokens", "total_output_tokens",
                      "generation_seconds", "truncated"]:
            values = [r[field] for r in responses]
            qr[field] = average(values) if all(v is not None for v in values) else None
        question_rows.append(qr)

    def aggregate(qrows):
        result = {"questions": len(qrows), "unique_questions": len({q["question_id"] for q in qrows})}
        for field in ["correctness", "completeness", "evidence_exact", "evidence_f1", "distractor_cited", "invalid_cited",
                      "reasoning_tokens", "total_output_tokens", "generation_seconds", "truncated"]:
            values = [q[field] for q in qrows if q[field] is not None]
            result[field] = average(values) if len(values) == len(qrows) else None
            result[f"{field}_scored_questions"] = len(values)
            result[f"{field}_partial_mean"] = average(values)
        return result

    summary = {"run_fingerprint": meta["run_fingerprint"], "config": meta["config"],
               "overall": aggregate(question_rows), "expected_responses": len(response_rows),
               "saved_responses": sum(r["status"] != "pending" for r in response_rows),
               "successful_generations": sum(r["status"] == "ok" for r in response_rows),
               "inference_errors": sum(r["status"] == "error" for r in response_rows),
               "judged_responses": sum(r["judge_status"] == "complete" for r in response_rows),
               "responses_needing_review": sum(r["judge_status"] == "review" for r in response_rows),
               "human_adjudicated_responses": sum(key in predictions and item.get("prediction_hash") == digest(predictions[key]) for key, item in human.items()),
               "truncated_responses": sum(r["truncated"] is True for r in response_rows),
               "missing_reasoning_boundaries": sum(r["status"] == "ok" and r["reasoning_tokens"] is None for r in response_rows),
               "answer_parse_failures": sum(p["status"] == "ok" and not p.get("final_answer") for p in predictions.values()),
               "evidence_parse_failures": sum("invalid_evidence_format" in p.get("parse_errors", []) for p in predictions.values()),
               "notes": ["Metric fractions use the 0-1 scale.",
                   "Primary metrics stay null until every question has all required scores; partial means are explicitly labeled.",
                   f"{meta['config']['responses']} response(s) averaged within each question/context. CI resamples source documents.",
                   "Evidence-page scores in oracle clean contexts are weak grounding tests.",
                   "Use by_condition for primary comparisons; overall pools context examples.",
                   "Infrastructure errors are unscored; valid generations without final answers score zero."],
    }
    for field in ["reasoning_tokens", "total_output_tokens", "generation_seconds"]:
        values = [r[field] for r in response_rows if r[field] is not None]
        summary[f"mean_{field}"] = average(values)
        summary[f"median_{field}"] = statistics.median(values) if values else None
    summary["generation_gpu_hours"] = sum(r["generation_seconds"] or 0 for r in response_rows) / 3600
    summary["recorded_active_gpu_hours"] = sum(a["gpu_active_wall_seconds"] + a.get("model_loading_seconds", 0)
                                               for a in read_jsonl(run_dir / "attempts.jsonl")) / 3600
    summary["confidence_intervals_95"] = {field: bootstrap_document_ci(question_rows, field)
                                        for field in ["correctness", "completeness"]}
    conditions = defaultdict(list)
    for q in question_rows:
        conditions[q["variant_id"]].append(q)
    summary["by_condition"] = {name: {**aggregate(members), "confidence_intervals_95": {
        field: bootstrap_document_ci(members, field) for field in ("correctness", "completeness")}}
        for name, members in sorted(conditions.items())}
    tables = []
    for group_by in ["domain", "answer_type", "question_type", "gold_pages", "variant_id",
                     "num_distractors", "distractor_type", "gold_position"]:
        groups = defaultdict(list)
        for q in question_rows:
            groups[q[group_by]].append(q)
        for value, members in sorted(groups.items()):
            tables.append({"group_by": group_by, "group": value, **aggregate(members)})
    write_json(run_dir / "summary.json", summary)
    write_jsonl(run_dir / "response_metrics.jsonl", response_rows)
    write_jsonl(run_dir / "question_metrics.jsonl", question_rows)
    with (run_dir / "breakdowns.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(tables[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tables)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    summarize(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
