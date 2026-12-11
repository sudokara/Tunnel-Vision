"""Build an offline HTML review page; exported labels use the existing adjudicator."""
import argparse
import base64
import json
import mimetypes
from pathlib import Path
import re

from .adjudicate import adjudicate
from .common import append_jsonl, digest, example_id, latest_records, read_jsonl


def reuse_human_reviews(run_dir, rows, history_root):
    """Reuse exact reviewed answers with identical claims and supplied page sets."""
    def inputs(root):
        manifest = read_jsonl(root / "manifest.jsonl")
        meta = json.loads((root / "run.json").read_text())
        if digest(manifest) != meta["config"]["manifest_hash"]:
            raise ValueError(f"Run manifest hash mismatch: {root}")
        return ({example_id(q): q for q in manifest},
                latest_records(root / "predictions.jsonl"), latest_records(root / "judgments.jsonl"))

    def signature(question, prediction, judgment):
        return digest([question["question_id"], question["question"], question["gold_answer"],
                       prediction["final_answer"], judgment["claims"],
                       question.get("dataset_revision"), judgment.get("judge", {}).get("rubric_id"),
                       sorted(question["gold_page_ids"]),
                       sorted(question.get("context_page_ids", question["gold_page_ids"]))])

    questions, predictions, judgments = inputs(run_dir)
    history = {}
    if history_root:
        for path in sorted(Path(history_root).rglob("human_judgments.jsonl")):
            old_questions, old_predictions, old_judgments = inputs(path.parent)
            for key, human in latest_records(path).items():
                prediction, judgment = old_predictions.get(key), old_judgments.get(key)
                if prediction is None or judgment is None or human["prediction_hash"] != digest(prediction):
                    continue
                if judgment["prediction_hash"] != digest(prediction):
                    continue
                sig = signature(old_questions[key[0]], prediction, judgment)
                history.setdefault(sig, []).append((human, path.parent, key))

    current = latest_records(run_dir / "human_judgments.jsonl")
    pending, reused = [], []
    for row in rows:
        key = (example_id(row), row["sample_id"])
        prediction = predictions.get(key)
        if prediction is None or row["judge"]["prediction_hash"] != digest(prediction):
            raise ValueError(f"Review is stale or does not match this run: {key}")
        if key in current and current[key]["prediction_hash"] == digest(prediction) and not current[key]["needs_review"]:
            continue
        matches = history.get(signature(questions[key[0]], prediction, row["judge"]), [])
        labels = {digest([h["correct"], h["coverage"]]) for h, _, _ in matches}
        if len(labels) == 1:
            human, source, old_key = matches[0]
            reused.append({**row, "human_correct": human["correct"], "human_coverage": human["coverage"],
                           "human_notes": f"Reused exact human decision from {source}, {old_key}: "
                                          + human.get("explanation", "")})
        else:
            if len(labels) > 1:
                print(f"Conflicting previous human decisions; leaving {key} for review.")
            pending.append(row)
    if reused:
        path = run_dir / "reused_reviews.jsonl"
        for row in reused:
            append_jsonl(path, row)
        adjudicate(run_dir, path)
    print(f"Reused {len(reused)} previous human decisions; {len(pending)} cases remain for review.")
    return pending


def build_review(run_dir, data_root, audit_file=None, output=None, history_root=None):
    run_dir, data_root = Path(run_dir), Path(data_root).resolve()
    audit_file = Path(audit_file) if audit_file else run_dir / "review_queue.jsonl"
    output = Path(output) if output else run_dir / "human_review.html"
    if not audit_file.is_file():
        raise ValueError(f"Review file not found: {audit_file}")
    rows = read_jsonl(audit_file)
    run = json.loads((run_dir / "run.json").read_text())
    manifest = read_jsonl(run_dir / "manifest.jsonl")
    if digest(manifest) != run["config"]["manifest_hash"]:
        raise ValueError("Run manifest hash mismatch")
    questions = {example_id(row): row for row in manifest}
    predictions = latest_records(run_dir / "predictions.jsonl")
    rows = reuse_human_reviews(run_dir, rows, history_root)
    images, cases, seen = {}, [], set()
    for row in rows:
        key = (example_id(row), row["sample_id"])
        if key in seen:
            raise ValueError(f"Duplicate review case: {key}")
        seen.add(key)
        prediction = predictions.get(key)
        if prediction is None or row["judge"]["prediction_hash"] != digest(prediction):
            raise ValueError(f"Review is stale or does not match this run: {key}")
        question = questions[key[0]]
        if (row["question"], row["reference_answer"], row["candidate_final_answer"]) != (
                question["question"], question["gold_answer"], prediction["final_answer"]):
            raise ValueError(f"Review text does not match this run: {key}")
        paths = question.get("context_image_paths", question["gold_image_paths"])
        page_ids = question.get("context_page_ids", question["gold_page_ids"])
        if not paths or len(paths) != len(page_ids):
            raise ValueError(f"Invalid supplied pages: {key}")
        pages = []
        for path, page_id in zip(paths, page_ids):
            image_path = (data_root / path).resolve()
            if not image_path.is_relative_to(data_root):
                raise ValueError(f"Image escapes data root: {path}")
            mime = mimetypes.guess_type(path)[0]
            if mime not in {"image/png", "image/jpeg", "image/webp"}:
                raise ValueError(f"Unsupported page image: {path}")
            if path not in images:
                images[path] = f"data:{mime};base64," + base64.b64encode(image_path.read_bytes()).decode()
            pages.append({"image": path, "id": page_id,
                          "gold": page_id in question["gold_page_ids"],
                          "cited": page_id in prediction.get("predicted_page_ids", [])})
        cases.append({"audit": row, "variant": question.get("variant_id", "clean"), "pages": pages})
    adapter = run["config"].get("adapter")
    run_name = Path(adapter).parent.name if adapter else (
        run_dir.parent.name if run_dir.name.startswith(("test_", "val_")) else run_dir.name)
    suffix = "_" + run_dir.name if run_dir.name.startswith("test_") else ""
    download_name = "human_review_" + re.sub(r"[^a-zA-Z0-9_-]+", "_", run_name + suffix) + ".jsonl"
    payload = {"cases": cases, "images": images, "run_name": run_name, "download_name": download_name,
               "storage_key": "unidoc-human-review-" + digest([run["run_fingerprint"], rows])}
    # Escape script terminators in untrusted questions and model outputs.
    data = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    template = Path(__file__).with_name("review.html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__REVIEW_DATA__", data), encoding="utf-8")
    print(f"Wrote {output.resolve()} ({len(cases)} cases, {len(images)} embedded images)")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/unidoc_source"))
    parser.add_argument("--audit-file", type=Path, help="Defaults to the run's review_queue.jsonl")
    parser.add_argument("--output", type=Path, help="Defaults to the run's human_review.html")
    parser.add_argument("--history-root", type=Path, help="Search this directory for matching applied human reviews")
    args = parser.parse_args()
    build_review(args.run_dir, args.data_root, args.audit_file, args.output, args.history_root)


if __name__ == "__main__":
    main()
