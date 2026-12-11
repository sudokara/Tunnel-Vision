"""Run the project's fixed-claim rubric over the verified document-guided output."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
import time

from prepare import RUN
from tunnel_vision.common import append_jsonl, digest, latest_records, read_jsonl, write_json, write_jsonl
from tunnel_vision.judge import chunks, validate_items
from tunnel_vision.judge_prompts import CLAIM_INSTRUCTIONS, CLAIM_SCHEMA, GRADE_INSTRUCTIONS, GRADE_SCHEMA, RUBRIC_ID

MODEL = "gpt-6.1-sol"
PROVIDER = {"backend": "codex", "model": MODEL, "rubric_id": RUBRIC_ID, "reference_based": True}
GRADE = GRADE_INSTRUCTIONS + "\nFor unambiguous cases, keep explanation to 10 words or fewer, or give an empty string for fully correct cases. Keep any material errors and review reasons specific and brief."
LOGS = Path(__file__).resolve().parent / "requests"

def now():
    return datetime.now(timezone.utc).isoformat()

def call(items, stage):
    instructions = CLAIM_INSTRUCTIONS if stage == "claims" else GRADE
    schema = CLAIM_SCHEMA if stage == "claims" else GRADE_SCHEMA
    prompt = instructions + "\nINPUT DATA:\n" + json.dumps({"items": items}, ensure_ascii=False)
    request_hash = digest(prompt)
    LOGS.mkdir(exist_ok=True)
    saved = LOGS / f"{stage}-{request_hash}.json"
    if saved.exists():
        return validate_items(json.loads(saved.read_text()), items, stage), request_hash
    with tempfile.TemporaryDirectory(prefix="document-guided-judge-") as directory:
        tmp = Path(directory)
        write_json(tmp / "schema.json", schema)
        command = [
            "codex", "exec", "--ignore-user-config", "--skip-git-repo-check", "--sandbox", "read-only",
            "--ephemeral", "--color", "never", "--model", MODEL, "-c", 'model_reasoning_effort="low"',
            "--output-schema", str(tmp / "schema.json"), "--output-last-message", str(tmp / "answer.json"), "-",
        ]
        log = LOGS / f"{stage}-{request_hash}.log"
        with log.open("w") as f:
            result = subprocess.run(command, input=prompt, text=True, stdout=f, stderr=f, cwd=tmp, timeout=155)
        if result.returncode:
            message = log.read_text().splitlines()[-1][:250]
            raise RuntimeError(f"Judge exited {result.returncode}: {message}")
        raw = json.loads((tmp / "answer.json").read_text())
        validated = validate_items(raw, items, stage)
        write_json(saved, raw)
        return validated, request_hash

def resilient(items, stage, retry=True):
    try:
        grades, prompt_hash = call(items, stage)
        return [(grade, prompt_hash) for grade in grades]
    except (RuntimeError, ValueError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        print(f"{stage} batch of {len(items)} needs retry: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
        if "usage limit" in str(exc).lower() or "rate limit" in str(exc).lower():
            raise
        if len(items) > 5:
            mid = len(items)//2
            return resilient(items[:mid], stage) + resilient(items[mid:], stage)
        if retry:
            time.sleep(3)
            return resilient(items, stage, retry=False)
        raise

def evaluate(workers, grade_batch):
    config = json.loads((RUN / "run.json").read_text())
    manifest = read_jsonl(RUN / "manifest.jsonl")
    predictions = latest_records(RUN / "predictions.jsonl")
    assert digest(manifest) == config["config"]["manifest_hash"]
    assert all(p["run_fingerprint"] == config["run_fingerprint"] for p in predictions.values())
    by_question = {}
    for row in manifest:
        qid = row["question_id"]
        existing = by_question.setdefault(qid, row)
        assert (row["gold_answer"], row["question"]) == (existing["gold_answer"], existing["question"])
    cache = RUN / "reference_claims.jsonl"
    judge_path = RUN / "judgments.jsonl"
    keys = {qid: digest([PROVIDER, qid, r["question"], r["gold_answer"]]) for qid, r in by_question.items()}
    claims = {r["cache_key"]:r for r in read_jsonl(cache, repair_tail=True)}
    missing = [qid for qid in sorted(by_question) if keys[qid] not in claims]
    print(f"Using {len(keys)-len(missing)}/{len(keys)} existing reference checklists.", flush=True)
    write_json(RUN / "judge_config.json", {"config": PROVIDER,
               "run_fingerprint": config["run_fingerprint"],
               "reasoning_effort": "low", "explanation_note": "Brief explanations requested; scoring rubric unchanged."})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(resilient, [{"question_id":qid, "question":by_question[qid]["question"],
                       "reference_answer":by_question[qid]["gold_answer"]} for qid in batch], "claims")
                for batch in chunks(missing, 12)]
        for job in as_completed(jobs):
            for item, prompt_hash in job.result():
                k = keys[item["question_id"]]
                record = dict(item, cache_key=k, judge=PROVIDER, prompt_hash=prompt_hash, created_at=now())
                append_jsonl(cache, record)
                claims[k] = record
            print(f"Reference checklists {sum(k in claims for k in keys.values())}/{len(keys)}", flush=True)
        candidates = sorted((p for p in predictions.values() if p["status"]=="ok" and p.get("final_answer")),
                            key=lambda p: p["example_id"])
        prior = latest_records(judge_path, repair_tail=True)
        todo = [p for p in candidates if (p["example_id"],p["sample_id"]) not in prior]
        for p in candidates:
            key = (p["example_id"],p["sample_id"])
            if key in prior and prior[key]["prediction_hash"] != digest(p):
                raise ValueError(f"Existing judgment fingerprint mismatch for {key}")
        started = time.monotonic()
        completed_before = len(candidates) - len(todo)
        completed = completed_before
        flags = sum(r["needs_review"] for r in prior.values())
        print(f"Judging {len(todo)} remaining final answers in batches of {grade_batch} with {workers} workers.", flush=True)
        def batch_job(batch):
            opaque = {digest([p["example_id"],p["sample_id"]])[:16]:p for p in batch}
            items = []
            for key,p in opaque.items():
                qid = p["question_id"]
                r = by_question[qid]
                items.append({"question_id":key, "sample_id":p["sample_id"], "question":r["question"],
                             "reference_answer":r["gold_answer"], "required_claims":claims[keys[qid]]["claims"],
                             "candidate_final_answer":p["final_answer"]})
            result = []
            for item,prompt_hash in resilient(items,"grade"):
                p = opaque[item["question_id"]]
                qid = p["question_id"]
                result.append(dict(item,question_id=qid,example_id=p["example_id"],
                    prediction_hash=digest(p),judge=PROVIDER,prompt_hash=prompt_hash,created_at=now(),
                    claims=claims[keys[qid]]["claims"],completeness=sum(item["coverage"])/len(item["coverage"])))
            return result
        errors = []
        futures = [pool.submit(batch_job, batch) for batch in chunks(todo, grade_batch)]
        for job in as_completed(futures):
            try:
                batch = job.result()
            except (RuntimeError, ValueError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
                errors.append(str(exc))
                print(f"Failed batch, leaving it eligible for resume: {str(exc)[:225]}",flush=True)
                if any(t in str(exc).lower() for t in ("usage limit","rate limit")):
                    for waiting in futures:
                        waiting.cancel()
                    raise
                continue
            for record in batch:
                append_jsonl(judge_path, record)
            completed += len(batch)
            flags += sum(r["needs_review"] for r in batch)
            seconds = time.monotonic()-started
            remaining = (len(candidates)-completed)*seconds/max(1,completed-completed_before)
            print(f"Judgments {completed}/{len(candidates)} | {flags} flagged | ETA {remaining/60:.1f} min",flush=True)
    judged = latest_records(judge_path)
    by_id = {r["example_id"]: r for r in manifest}
    audits = []
    for p in sorted(candidates, key=lambda p: digest([42,p["example_id"]])):
        item = judged.get((p["example_id"],p["sample_id"]))
        if item:
            q = by_id[p["example_id"]]
            audits.append({"question_id":p["question_id"],"example_id":p["example_id"],"sample_id":p["sample_id"],
                           "question":q["question"],"reference_answer":q["gold_answer"],
                           "candidate_final_answer":p["final_answer"],"gold_page_ids":q["gold_page_ids"],"judge":item})
    write_jsonl(RUN / "audit_sample.jsonl",audits[:30])
    write_jsonl(RUN / "review_queue.jsonl",[r for r in audits if r["judge"]["needs_review"]])
    if errors:
        raise RuntimeError(f"{len(errors)} batches remain. Resume this command.")
    assert len(audits) == len(candidates) == 1107
    print(f"Finished {len(audits)} responses, including {flags} flagged reviews.",flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=24)
    args = p.parse_args()
    evaluate(args.workers,args.batch_size)
