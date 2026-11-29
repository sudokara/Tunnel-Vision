"""Explicit local-only judging command. Uses signed-in Codex CLI or optional Gemini API."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .common import append_jsonl, digest, example_id, exclusive_lock, latest_records, read_jsonl, utc_now, write_json, write_jsonl
from .judge_prompts import CLAIM_INSTRUCTIONS, CLAIM_SCHEMA, GRADE_INSTRUCTIONS, GRADE_SCHEMA, RUBRIC_ID


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def validate_items(result, expected, stage):
    if not isinstance(result, dict) or set(result) != {"items"} or not isinstance(result["items"], list):
        raise ValueError("Judge must return an object with an items array")
    keys = [(x["question_id"], x["sample_id"]) if stage == "grade" else x["question_id"]
            for x in expected]
    received = []
    for item in result["items"]:
        if not isinstance(item, dict):
            raise ValueError("Malformed judge item")
        if stage == "claims":
            if set(item) != {"question_id", "claims"}:
                raise ValueError("Unexpected claim fields")
            claims = item["claims"]
            if not isinstance(claims, list) or not 1 <= len(claims) <= 16 or any(
                    not isinstance(c, str) or not c.strip() for c in claims):
                raise ValueError("Expected 1-16 nonempty claims")
            received.append(item["question_id"])
        else:
            if set(item) != {"question_id", "sample_id", "correct", "coverage", "material_errors", "needs_review", "explanation"}:
                raise ValueError("Unexpected grading fields")
            key = (item["question_id"], item["sample_id"])
            source = next((e for e in expected if (e["question_id"], e["sample_id"]) == key), None)
            if source is None:
                raise ValueError("Unexpected question/response ID")
            if not isinstance(item["coverage"], list) or len(item["coverage"]) != len(source["required_claims"]) or any(type(v) is not bool for v in item["coverage"]):
                raise ValueError("Claim coverage must contain exactly one boolean per required claim")
            if type(item["correct"]) is not bool or type(item["needs_review"]) is not bool:
                raise ValueError("Judgments must use boolean values")
            if not isinstance(item["material_errors"], list) or any(not isinstance(e, str) for e in item["material_errors"]) or not isinstance(item["explanation"], str):
                raise ValueError("Invalid explanation/error fields")
            if item["correct"] and (not all(item["coverage"]) or item["material_errors"]):
                raise ValueError("Correct verdict contradicts claim coverage/material errors")
            received.append(key)
    if len(received) != len(keys) or set(received) != set(keys):
        raise ValueError("Judge omitted, duplicated, or changed identifiers")
    return result["items"]


class Provider:
    def __init__(self, backend, model, timeout, request_delay=0):
        self.backend, self.model, self.timeout = backend, model, timeout
        self.request_delay = request_delay
        self.last_request = None
        if backend == "codex":
            if not shutil.which("codex"):
                raise RuntimeError("Install Codex CLI locally and run codex login first")
            auth = subprocess.run(["codex", "login", "status"], capture_output=True, text=True, timeout=30)
            if auth.returncode:
                raise RuntimeError("Codex is not signed in. Run codex login on this machine.")
        else:
            from google import genai
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("Set GEMINI_API_KEY for --backend gemini")
            self.client = genai.Client(api_key=key,
                http_options={"timeout": int(timeout * 1000)})

    def call(self, prompt, schema):
        if self.last_request is not None:
            time.sleep(max(0, self.request_delay - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        if self.backend == "codex":
            with tempfile.TemporaryDirectory(prefix="unidoc-judge-") as directory:
                work = Path(directory)
                write_json(work / "schema.json", schema)
                command = ["codex", "exec", "--ignore-user-config", "--skip-git-repo-check",
                    "--sandbox", "read-only", "--ephemeral", "--model", self.model,
                    "--output-schema", str(work / "schema.json"),
                    "--output-last-message", str(work / "answer.json"), "-"]
                result = subprocess.run(command, input=prompt, text=True, capture_output=True,
                                        cwd=work, timeout=self.timeout)
                if result.returncode or not (work / "answer.json").exists():
                    raise RuntimeError(f"Codex judge exited {result.returncode}: {result.stderr[-1200:]}")
                return json.loads((work / "answer.json").read_text())
        result = self.client.models.generate_content(model=self.model, contents=prompt,
            config={"temperature": 0, "response_mime_type": "application/json",
                    "response_json_schema": schema})
        return json.loads(result.text)


def request(provider, instructions, schema, items, stage, retries, delay):
    prompt = instructions + "\nINPUT DATA:\n" + json.dumps({"items": items}, ensure_ascii=False)
    for attempt in range(retries + 1):
        try:
            result = provider.call(prompt, schema)
            return validate_items(result, items, stage), digest(prompt)
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"Judge retry {attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(delay * 2**attempt)
    raise AssertionError("Unreachable")


def judge(args):
    root = Path(args.run_dir)
    run = json.loads((root / "run.json").read_text())
    manifest = read_jsonl(root / "manifest.jsonl")
    if digest(manifest) != run["config"]["manifest_hash"]:
        raise ValueError("Run manifest hash mismatch")
    by_id = {example_id(q): q for q in manifest}
    by_question = {}
    for q in manifest:
        old = by_question.setdefault(q["question_id"], q)
        if (old["question"], old["gold_answer"]) != (q["question"], q["gold_answer"]):
            raise ValueError("Variants of one question have different references")
    predictions = latest_records(root / "predictions.jsonl")
    if any(p["run_fingerprint"] != run["run_fingerprint"] for p in predictions.values()):
        raise ValueError("Prediction fingerprint mismatch")
    candidates = sorted([p for p in predictions.values() if p["status"] == "ok" and p.get("final_answer")],
                        key=lambda p: (example_id(p), p["sample_id"]))
    if any(example_id(p) not in by_id or p["question_id"] != by_id[example_id(p)]["question_id"] for p in candidates):
        raise ValueError("Unexpected prediction question ID")
    if args.dry_run:
        preview = [{"question_id": p["question_id"], "sample_id": p["sample_id"],
                    "question": by_id[example_id(p)]["question"],
                    "reference_answer": by_id[example_id(p)]["gold_answer"],
                    "candidate_final_answer": p["final_answer"]}
                   for p in candidates[:args.batch_size]]
        write_json(root / "judge_preview.json", {"rubric_id": RUBRIC_ID,
            "claims_instructions": CLAIM_INSTRUCTIONS, "grading_instructions": GRADE_INSTRUCTIONS,
            "eligible_responses": len(candidates), "example_inputs": preview})
        print("Wrote judge_preview.json. No Codex/API invocation.")
        return
    provider_config = {"backend": args.backend, "model": args.judge_model, "rubric_id": RUBRIC_ID,
                       "reference_based": True}
    suffix = "" if args.judgment_name == "primary" else f".{args.judgment_name}"
    with exclusive_lock(root / f".judge{suffix}.lock"):
        config_path = root / f"judge_config{suffix}.json"
        if config_path.exists() and json.loads(config_path.read_text())["config"] != provider_config:
            raise ValueError("Judge configuration changed. Use --judgment-name for a separate judge comparison.")
        version = None
        if args.backend == "codex":
            version = subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        write_json(config_path, {"config": provider_config, "codex_version": version,
                                 "run_fingerprint": run["run_fingerprint"]})
        out = root / f"judgments{suffix}.jsonl"
        done = latest_records(out, repair_tail=True)
        todo = [p for p in candidates if (example_id(p), p["sample_id"]) not in done or
                done[(example_id(p), p["sample_id"])]["prediction_hash"] != digest(p)]
        if args.limit is not None:
            todo = todo[:args.limit]
        if not todo:
            print("No unjudged valid final answers. Missing/malformed answers score zero locally.")
            return
        provider = Provider(args.backend, args.judge_model, args.timeout, args.request_delay)
        cache_path = Path(args.claims_cache) if args.claims_cache else root.parent / "reference_claims.jsonl"
        with exclusive_lock(cache_path.with_suffix(".lock")):
            cached = {r["cache_key"]: r for r in read_jsonl(cache_path, repair_tail=True)}

            def cache_key(q):
                return digest([provider_config, q["question_id"], q["question"], q["gold_answer"]])

            questions = [by_question[qid] for qid in sorted({p["question_id"] for p in todo})]
            missing = [q for q in questions if cache_key(q) not in cached]
            for batch in chunks(missing, args.batch_size):
                items = [{"question_id": q["question_id"], "question": q["question"],
                          "reference_answer": q["gold_answer"]} for q in batch]
                result, prompt_hash = request(provider, CLAIM_INSTRUCTIONS, CLAIM_SCHEMA, items,
                                             "claims", args.retries, args.retry_delay)
                for item in result:
                    record = {**item, "cache_key": cache_key(by_question[item["question_id"]]),
                              "judge": provider_config, "prompt_hash": prompt_hash, "created_at": utc_now()}
                    append_jsonl(cache_path, record)
                    cached[record["cache_key"]] = record
                print(f"Cached reference claims for {len(batch)} questions", flush=True)

            for batch in chunks(todo, args.batch_size):
                # Opaque IDs hide variant names such as nearby_2_middle from the judge.
                opaque = {(digest([example_id(p), p["sample_id"]])[:20], p["sample_id"]): p for p in batch}
                items = [{"question_id": key[0], "sample_id": p["sample_id"],
                    "question": by_question[p["question_id"]]["question"],
                    "reference_answer": by_question[p["question_id"]]["gold_answer"],
                    "required_claims": cached[cache_key(by_question[p["question_id"]])]["claims"],
                    "candidate_final_answer": p["final_answer"]} for key, p in opaque.items()]
                result, prompt_hash = request(provider, GRADE_INSTRUCTIONS, GRADE_SCHEMA, items,
                                             "grade", args.retries, args.retry_delay)
                for item in result:
                    p = opaque[(item["question_id"], item["sample_id"])]
                    record = {**item, "question_id": p["question_id"], "prediction_hash": digest(p), "judge": provider_config,
                        "prompt_hash": prompt_hash, "created_at": utc_now(),
                        "claims": cached[cache_key(by_question[p["question_id"]])]["claims"],
                        "completeness": sum(item["coverage"]) / len(item["coverage"])}
                    if "example_id" in p:
                        record["example_id"] = p["example_id"]
                    append_jsonl(out, record)
                print(f"Saved {len(batch)} response judgments", flush=True)
        judged = latest_records(out)
        audit = []
        for p in sorted(candidates, key=lambda p: digest([42, p["question_id"], p["sample_id"]])):
            item = judged.get((example_id(p), p["sample_id"]))
            if item and item["prediction_hash"] == digest(p):
                q = by_id[example_id(p)]
                audit.append({"question_id": q["question_id"], **({"example_id": example_id(p)} if "example_id" in p else {}),
                    "sample_id": p["sample_id"],
                    "question": q["question"], "reference_answer": q["gold_answer"],
                    "candidate_final_answer": p["final_answer"], "gold_page_ids": q["gold_page_ids"],
                    "domain": q["domain"], "answer_type": q["answer_type"], "judge": item,
                    "human_correct": None, "human_coverage": None, "human_notes": ""})
        write_jsonl(root / f"audit_sample{suffix}.jsonl", audit[:args.audit_size])
        write_jsonl(root / f"review_queue{suffix}.jsonl", [item for item in audit if item["judge"]["needs_review"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--backend", choices=["codex", "gemini"], default="codex")
    parser.add_argument("--judge-model", help="Exact model available to your Codex account or Gemini project")
    parser.add_argument("--judgment-name", default="primary", help="Use a different name for an independent judge comparison")
    parser.add_argument("--claims-cache", help="Shared cache across T4/A100 runs")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Maximum new response judgments this invocation")
    parser.add_argument("--audit-size", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=5)
    parser.add_argument("--request-delay", type=float, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.judgment_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.judgment_name):
        parser.error("--judgment-name must contain only letters, digits, underscores, and hyphens")
    if not args.dry_run and not args.judge_model:
        parser.error("--judge-model is required: choose one available in your local Codex/Gemini account")
    if min(args.batch_size, args.timeout) <= 0 or args.retries < 0 or args.retry_delay < 0 or args.request_delay < 0 or args.audit_size < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid batch size, limit, timing, retry, or audit setting")
    judge(args)


if __name__ == "__main__":
    main()
