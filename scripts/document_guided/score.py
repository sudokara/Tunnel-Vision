"""Compute citation metrics and distinguish provisional from settled answer scores."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import json
from statistics import mean

from prepare import RUN
from tunnel_vision.common import digest, latest_records, read_jsonl, write_json
from tunnel_vision.summarize import summarize

def counts_and_scores(rows, graded):
    eligible = [r for r in rows if r["judge_status"] not in ("not_needed", "inference_error")]
    paired = [(r, graded.get((r["example_id"], r["sample_id"]))) for r in eligible]
    ready = [j for r, j in paired if j and r["judge_status"] == "complete"]
    judgments = [j for r, j in paired if j]
    by_metric = {}
    for metric in ("correctness", "completeness"):
        key = "correct" if metric == "correctness" else metric
        by_metric[metric] = {
            "fixed_rubric_provisional": mean(j[key] for j in judgments) if judgments else None,
            "settled_only": mean(j[key] for j in ready) if ready else None,
            "full_panel_with_empty_answers_scored_zero": (
                sum(j[key] for j in judgments) / len(rows) if len(judgments) == len(eligible) else None
            ),
        }
    return {
        "responses": len(rows), "nonempty_answers": len(eligible),
        "empty_answers": sum(r["judge_status"] == "not_needed" for r in rows),
        "judgments_saved": len(judgments), "settled_judgments": len(ready),
        "flagged_judgments": sum(r["judge_status"] == "review" for r,_ in paired),
        "evidence_f1_all_responses": mean(r["evidence_f1"] for r in rows),
        "evidence_f1_nonempty_answers": mean(r["evidence_f1"] for r in eligible) if eligible else None,
        **by_metric,
    }

def score(root=RUN):
    root = Path(root)
    with redirect_stdout(None):
        summary = summarize(root)
    metrics = read_jsonl(root / "response_metrics.jsonl")
    manifest = {r["example_id"]: r for r in read_jsonl(root / "manifest.jsonl")}
    predictions = latest_records(root / "predictions.jsonl")
    grades = latest_records(root / "judgments.jsonl", repair_tail=True)
    assert len(metrics) == len(manifest) == len(predictions) == 1152
    assert all(grades[k]["prediction_hash"] == digest(predictions[k]) for k in grades)
    assert all(r["status"] == "ok" for r in metrics)
    groups = defaultdict(list)
    for row in metrics:
        variant = manifest[row["example_id"]]["variant_id"]
        groups["all"].append(row)
        groups[variant].append(row)
        if variant != "clean":
            groups["noisy"].append(row)
    report = {name: counts_and_scores(rows, grades) for name, rows in groups.items()}
    assert len(report) == 11
    assert report["all"]["nonempty_answers"] == 1107
    assert report["all"]["empty_answers"] == 45
    assert report["all"]["judgments_saved"] == len(grades)
    summary["answer_scoring"] = {
        "rates": report,
        "provisional_note": "Provisional means include the judge's tentative scores for ambiguous references. Settled-only means omit those flagged cases.",
        "empty_answer_note": "Primary part of the summary follows the branch convention of scoring empty final answers as zero. The nonempty-answer means in this section support the comparison specified in the supplied README.",
        "evidence_note": "Evidence F1 is exact page-ID set comparison against the annotated gold pages."
    }
    summary["notes"] = [
        "One response per question per layout. Confidence intervals resample source documents."
        if note.startswith("Two responses") else note
        for note in summary["notes"]
    ]
    write_json(root / "summary.json", summary)
    audit = Counter(r["judge_status"] for r in metrics)
    print(json.dumps({"all":report["all"],"clean":report["clean"],
                      "noisy":report["noisy"],"status":audit},indent=2))
    return summary

if __name__ == "__main__":
    score()
