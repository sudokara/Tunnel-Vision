"""Verify and merge the six saved inference shards for evaluation."""
import os
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from tunnel_vision.common import digest, read_jsonl, write_json, write_jsonl

PROJECT = Path(os.environ.get("TUNNEL_VISION_PROJECT", Path(__file__).resolve().parents[2]))
SOURCE = Path(os.environ.get("TUNNEL_VISION_INPUTS", Path.home() / "Downloads")) / "document_guided_results"
RUN = PROJECT / "outputs/document_guided_evaluation"
DPO_CLAIMS = PROJECT / "outputs/modal_dpo_test32_judged/dpo/reference_claims.jsonl"

def prepare():
    manifest = read_jsonl(SOURCE / "manifest.jsonl")
    predictions = read_jsonl(SOURCE / "predictions.jsonl")
    run = json.loads((SOURCE / "run.json").read_text())
    assert digest(run["config"]) == run["run_fingerprint"]
    by_id = {r["example_id"]: r for r in predictions}
    assert len(by_id) == len(predictions) == len(manifest) == 1152
    assert {r["example_id"] for r in manifest} == set(by_id)
    assert Counter(r["question_id"] for r in manifest).most_common()[0][1] == 9
    shards = defaultdict(list)
    for row in manifest:
        p = by_id[row["example_id"]]
        assert p["question_id"] == row["question_id"] and p["sample_id"] == 0
        assert p["status"] == "ok"
        shards[p["run_fingerprint"]].append(row)
    provenance = []
    for fingerprint, rows in shards.items():
        shard_hash = digest(rows)
        assert digest({**run["config"], "manifest_hash": shard_hash}) == fingerprint
        provenance.append({"source_run_fingerprint": fingerprint, "manifest_hash": shard_hash,
                           "responses": len(rows), "questions": len({row["question_id"] for row in rows})})
    assert len(provenance) == 6
    config = {**run["config"], "manifest_hash": digest(manifest)}
    merged_fingerprint = digest(config)
    ready = dict(run, config=config, run_fingerprint=merged_fingerprint,
                 expected_questions=len(manifest), expected_responses=len(predictions),
                 unique_questions=len({r["question_id"] for r in manifest}))
    assert ready["unique_questions"] == 128
    merged = [
        dict(p, source_run_fingerprint=p["run_fingerprint"], run_fingerprint=merged_fingerprint)
        for p in predictions
    ]
    RUN.mkdir(exist_ok=True)
    saved = RUN / "run.json"
    if saved.exists() and json.loads(saved.read_text()) != ready:
        raise ValueError("Existing evaluation does not match the verified input")
    write_json(saved, ready)
    write_jsonl(RUN / "manifest.jsonl", manifest)
    write_jsonl(RUN / "predictions.jsonl", merged)
    write_json(RUN / "merge_provenance.json", {
        "source_export_sha256": {
            name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            for name in ("manifest.jsonl", "predictions.jsonl", "run.json")
        },
        "source_shards": provenance, "merged_run_fingerprint": merged_fingerprint,
        "metadata_note": "The input run.json described one shard. Each of the six shard fingerprints was reconstructed from its ordered manifest subset and the common inference settings.",
    })
    cache = RUN / "reference_claims.jsonl"
    if not cache.exists():
        copyfile(DPO_CLAIMS, cache)
    print(f"Verified {len(predictions)} saved responses on 128 questions, "
          f"{sum(p.get('final_answer') not in (None, '') for p in predictions)} ready for the judge.", flush=True)

if __name__ == "__main__":
    prepare()
