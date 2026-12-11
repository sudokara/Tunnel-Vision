import json
import re
import shutil
import subprocess

import pytest

from tunnel_vision.adjudicate import adjudicate
from tunnel_vision.common import digest, read_jsonl, write_json, write_jsonl
from tunnel_vision.review import build_review


def review_fixture(tmp_path):
    run, data = tmp_path / "run", tmp_path / "data"
    data.mkdir()
    (data / "gold.png").write_bytes(b"gold image")
    (data / "added.png").write_bytes(b"added image")
    q = {"question_id": "q", "example_id": "q__nearby", "variant_id": "nearby",
         "question": "What is shown? </script><script>alert(1)</script>", "gold_answer": "20 kg",
         "gold_image_paths": ["gold.png"], "gold_page_ids": ["gold"],
         "context_image_paths": ["added.png", "gold.png"], "context_page_ids": ["added", "gold"]}
    prediction = {"question_id": "q", "example_id": "q__nearby", "sample_id": 0,
                  "final_answer": "20 kilograms", "predicted_page_ids": ["gold"]}
    audit = {"question_id": "q", "example_id": "q__nearby", "sample_id": 0,
             "question": q["question"], "reference_answer": q["gold_answer"],
             "candidate_final_answer": prediction["final_answer"],
             "judge": {"prediction_hash": digest(prediction), "claims": ["20 kg"]},
             "human_correct": None, "human_coverage": None, "human_notes": ""}
    write_json(run / "run.json", {"config": {"manifest_hash": digest([q])}, "run_fingerprint": "run"})
    write_jsonl(run / "manifest.jsonl", [q])
    write_jsonl(run / "predictions.jsonl", [prediction])
    write_jsonl(run / "review_queue.jsonl", [audit])
    return run, data, audit


def test_standalone_review_preserves_order_and_adjudication_fields(tmp_path):
    run, data, audit = review_fixture(tmp_path)
    before = (run / "review_queue.jsonl").read_bytes()
    page = build_review(run, data).read_text()
    payload = json.loads(re.search(r'<script id="review-data" type="application/json">(.*?)</script>', page).group(1))
    assert payload["cases"][0]["audit"] == audit
    assert payload["run_name"] == "run"
    assert payload["download_name"] == "human_review_run.jsonl"
    assert [p["id"] for p in payload["cases"][0]["pages"]] == ["added", "gold"]
    assert [p["gold"] for p in payload["cases"][0]["pages"]] == [False, True]
    assert [p["cited"] for p in payload["cases"][0]["pages"]] == [False, True]
    assert all(src.startswith("data:image/png;base64,") for src in payload["images"].values())
    assert "</script><script>alert(1)</script>" not in page
    assert (run / "review_queue.jsonl").read_bytes() == before
    reviewed = {**payload["cases"][0]["audit"], "human_correct": True, "human_coverage": [True]}
    write_jsonl(run / "human_review.jsonl", [reviewed])
    adjudicate(run, run / "human_review.jsonl")
    assert read_jsonl(run / "human_judgments.jsonl")[0]["correct"] is True


@pytest.mark.parametrize("change", ["prediction", "reference", "manifest", "duplicate", "missing_image", "escaped_image"])
def test_review_rejects_stale_or_invalid_inputs(tmp_path, change):
    run, data, audit = review_fixture(tmp_path)
    if change == "prediction":
        prediction = read_jsonl(run / "predictions.jsonl")[0]
        write_jsonl(run / "predictions.jsonl", [{**prediction, "final_answer": "Changed"}])
    elif change == "reference":
        write_jsonl(run / "review_queue.jsonl", [{**audit, "reference_answer": "Changed"}])
    elif change == "manifest":
        write_jsonl(run / "manifest.jsonl", [])
    elif change == "duplicate":
        write_jsonl(run / "review_queue.jsonl", [audit, audit])
    elif change == "missing_image":
        (data / "gold.png").unlink()
    else:
        rows = read_jsonl(run / "manifest.jsonl")
        rows[0]["context_image_paths"][0] = "../outside.png"
        write_jsonl(run / "manifest.jsonl", rows)
        write_json(run / "run.json", {"config": {"manifest_hash": digest(rows)}, "run_fingerprint": "run"})
    with pytest.raises((ValueError, FileNotFoundError)):
        build_review(run, data)
    assert not (run / "human_review.html").exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for the browser-script unit test")
def test_review_controls_export_labels_that_adjudicator_accepts(tmp_path):
    run, data, audit = review_fixture(tmp_path)
    page = build_review(run, data)
    # Exercise the real page script against a minimal DOM, without a browser dependency.
    check = r"""
const assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const payload = html.match(/<script id="review-data" type="application\/json">(.*?)<\/script>/s)[1];
const script = html.match(/<script>\n(.*?)<\/script>/s)[1];
function element() {
  return {children: [], value: '', textContent: '', parentElement: {},
    append(...items) { this.children.push(...items); },
    replaceChildren() { this.children = []; }, add(item) { this.children.push(item); },
    setAttribute() {}, click() {}, remove() {}};
}
const elements = {}, document = {body: element(), createElement: element,
  getElementById(id) { return elements[id] ||= element(); }};
document.getElementById('review-data').textContent = payload;
const storage = new Map();
const context = {document, Option: function(text, value) { return {text, value}; }, Blob,
  localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)},
  URL: {createObjectURL: blob => { context.download = blob; return 'blob:test'; }, revokeObjectURL() {}},
  setTimeout: callback => callback()};
vm.runInNewContext(script, context);
assert.equal(elements.progress.textContent, '0 / 1 reviewed');
elements.export.onclick();
assert.equal(context.download, undefined);
elements.correct.value = 'true'; elements.correct.onchange();
elements.export.onclick();
assert.equal(context.download, undefined); // All claim decisions are required.
const claim = elements.claims.children[0].children[1];
claim.value = 'true'; claim.onchange();
elements.notes.value = 'Verified on the gold page'; elements.notes.oninput();
assert.equal(elements.progress.textContent, '1 / 1 reviewed');
elements.export.onclick();
context.download.text().then(text => {
  const rows = text.trim().split('\n').map(JSON.parse);
  assert.equal(rows.length, 1); assert.equal(rows[0].human_correct, true);
  assert.deepEqual(rows[0].human_coverage, [true]);
  assert.equal(rows[0].human_notes, 'Verified on the gold page');
  process.stdout.write(text);
}).catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(["node", "-e", check, str(page)], capture_output=True, text=True, check=True)
    labels = run / "human_review.jsonl"
    labels.write_text(result.stdout)
    exported = read_jsonl(labels)[0]
    assert exported["judge"]["prediction_hash"] == audit["judge"]["prediction_hash"]
    adjudicate(run, labels)
    assert read_jsonl(run / "human_judgments.jsonl")[0]["completeness"] == 1.0


@pytest.mark.parametrize("changed", [None, "answer", "claims", "pages", "page_order"])
def test_reuse_requires_same_answer_checklist_and_supplied_pages(tmp_path, changed):
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(); new_dir.mkdir()
    old, _, old_audit = review_fixture(old_dir)
    write_jsonl(old / "judgments.jsonl", [{**old_audit["judge"], "question_id": "q",
                                          "example_id": "q__nearby", "sample_id": 0}])
    write_jsonl(old / "filled.jsonl", [{**old_audit, "human_correct": True, "human_coverage": [True]}])
    adjudicate(old, old / "filled.jsonl")
    run, data, audit = review_fixture(new_dir)
    prediction = read_jsonl(run / "predictions.jsonl")[0]
    prediction["seed"] = 123  # Different prediction hash still permits reusing the same answer.
    if changed == "answer":
        prediction["final_answer"] = audit["candidate_final_answer"] = "30 kilograms"
    if changed == "claims":
        audit["judge"]["claims"] = ["20 kg", "An additional fact"]
    if changed in ("pages", "page_order"):
        manifest = read_jsonl(run / "manifest.jsonl")
        if changed == "pages":
            manifest[0]["context_page_ids"][0] = "different-added-page"
        else:
            manifest[0]["context_page_ids"].reverse()
            manifest[0]["context_image_paths"].reverse()
        write_jsonl(run / "manifest.jsonl", manifest)
        write_json(run / "run.json", {"config": {"manifest_hash": digest(manifest)}, "run_fingerprint": "run"})
    audit["judge"]["prediction_hash"] = digest(prediction)
    write_jsonl(run / "predictions.jsonl", [prediction])
    write_jsonl(run / "review_queue.jsonl", [audit])
    html = build_review(run, data, history_root=old_dir).read_text()
    payload = json.loads(re.search(r'<script id="review-data" type="application/json">(.*?)</script>', html).group(1))
    should_reuse = changed in (None, "page_order")
    assert len(payload["cases"]) == (0 if should_reuse else 1)
    applied = read_jsonl(run / "human_judgments.jsonl")
    assert len(applied) == (1 if should_reuse else 0)
    if applied:
        assert applied[0]["prediction_hash"] == digest(prediction)
        assert "Reused exact human decision" in applied[0]["explanation"]
        # Rebuilding an already-resolved queue never asks the human again.
        build_review(run, data)
        assert len(read_jsonl(run / "human_judgments.jsonl")) == 1


def test_conflicting_previous_reviews_remain_pending(tmp_path):
    for name, correct in [("old_yes", True), ("old_no", False)]:
        directory = tmp_path / name
        directory.mkdir()
        old, _, audit = review_fixture(directory)
        write_jsonl(old / "judgments.jsonl", [{**audit["judge"], "question_id": "q",
                                              "example_id": "q__nearby", "sample_id": 0}])
        write_jsonl(old / "filled.jsonl", [{**audit, "human_correct": correct, "human_coverage": [True]}])
        adjudicate(old, old / "filled.jsonl")
    directory = tmp_path / "new"
    directory.mkdir()
    run, data, _ = review_fixture(directory)
    html = build_review(run, data, history_root=tmp_path).read_text()
    payload = json.loads(re.search(r'<script id="review-data" type="application/json">(.*?)</script>', html).group(1))
    assert len(payload["cases"]) == 1
    assert not (run / "human_judgments.jsonl").exists()
