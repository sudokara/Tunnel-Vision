import argparse
import json
from pathlib import Path

import pytest

from tunnel_vision.common import append_jsonl, digest, latest_records, read_jsonl, write_json, write_jsonl
from tunnel_vision.infer import init_run, response_seed
from tunnel_vision.judge import judge, validate_items
from tunnel_vision.parsing import decode_generation, parse_final
from tunnel_vision.prepare import balanced_order, image_identity, normalize
from tunnel_vision.prompts import build_messages, IDIS_GUIDANCE, DOCUMENT_GUIDANCE
from tunnel_vision.summarize import evidence_scores, summarize
from tunnel_vision import DOMAINS, MODALITIES


def test_gpu_python_preflight_rejects_python39():
    from scripts.check_gpu_python import check_python
    with pytest.raises(ValueError, match="fresh --venv"):
        check_python((3, 9, 21))
    check_python((3, 11, 5))
    check_python((3, 12, 1))


def example(qid="q1"):
    return {"question_id": qid, "question": "What value is shown?", "gold_answer": "20 kg",
            "domain": "energy", "answer_type": "table_required", "question_type": "factual_retrieval",
            "gold_image_paths": ["images/energy/123/123_page_0001.png"],
            "gold_page_ids": ["energy/123/page_0001"], "source_document_ids": ["energy/123"]}


def fixture_run(tmp_path, responses=2):
    rows = [example()]
    config = {"manifest_hash": digest(rows), "responses": responses}
    meta = init_run(tmp_path, config, rows)
    return meta, rows


def prediction(meta, sample_id=0):
    return {"question_id": "q1", "sample_id": sample_id, "status": "ok",
            "run_fingerprint": meta["run_fingerprint"], "final_answer": "20 kilograms",
            "predicted_page_ids": ["energy/123/page_0001"], "parse_errors": [],
            "reasoning_tokens": 10, "total_output_tokens": 30, "generation_seconds": 1.0,
            "finish_reason": "stop"}


def test_nested_balanced_selection():
    rows = [{"question_id": f"{d}-{m}-{i}", "domain": d, "answer_type": m}
            for d in DOMAINS for m in MODALITIES for i in range(50)]
    order = balanced_order(rows, 42)
    assert len({r["question_id"] for r in order}) == 1600
    assert order == balanced_order(list(reversed(rows)), 42)
    assert order != balanced_order(rows, 43)
    assert all(sum(r["domain"] == d for r in order[:200]) == 25 for d in DOMAINS)
    assert all(sum(r["answer_type"] == m for r in order[:200]) == 50 for m in MODALITIES)
    assert set(r["question_id"] for r in order[:50]) < set(r["question_id"] for r in order[:200])


def test_paths_and_all_gold_pages_preserved():
    with pytest.raises(ValueError):
        image_identity("images/energy/../../secret.png")
    row = {"question": "question", "answer": "secret", "domain": "energy", "answer_type": "text_only",
           "question_type": "comparison", "gt_image_paths": ["images/energy/123/123_page_0003.png", "images/energy/123/123_page_0001.png"],
           "longdoc_image_paths": ["images/energy/123/123_page_0001.png", "images/energy/123/123_page_0003.png"]}
    normalized = normalize(row, "revision")
    assert normalized["gold_page_ids"] == ["energy/123/page_0001", "energy/123/page_0003"]
    messages = build_messages(normalized["question"], list(zip(normalized["gold_page_ids"], ["image1", "image3"])))
    text = json.dumps(messages)
    assert "secret" not in text and "main object" not in text and "visual attributes" not in text
    assert sum(item["type"] == "image" for item in messages[0]["content"]) == 2


def test_prompt_variants_preserve_baseline_and_page_inputs():
    pages = [("page1", "IMAGE1"), ("page2", "IMAGE2")]
    base = build_messages("QUESTION", pages)
    original = (
        "Question: QUESTION\n\n"
        "Answer the question using the provided document pages.\n"
        "Return your final response in this format:\n"
        "<answer>Your answer</answer>\n"
        '<evidence>["supporting page identifier", "another identifier if needed"]</evidence>\n'
        "Use the exact document page identifiers displayed with the images."
    )
    assert base[0]["content"][-1]["text"] == original
    for variant, guidance in [("idis", IDIS_GUIDANCE), ("document_guided", DOCUMENT_GUIDANCE)]:
        messages = build_messages("QUESTION", pages, variant)
        assert messages[0]["content"][:-1] == base[0]["content"][:-1]
        text = messages[0]["content"][-1]["text"]
        assert guidance in text
        assert text.replace(guidance + "\n", "") == original
        assert digest(messages) != digest(base)
    with pytest.raises(ValueError, match="Unknown prompt variant"):
        build_messages("QUESTION", pages, "typo")


class Tokenizer:
    eos_token_id = 1

    def encode(self, text, **kwargs):
        return [ord(c) + 10 for c in text]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return "".join(chr(i - 10) if i != 1 else ("" if skip_special_tokens else "<eos>") for i in ids)


def test_reasoning_boundary_and_token_counts():
    tok = Tokenizer()
    final = '<answer>20 kg</answer><evidence>["energy/123/page_0001"]</evidence>'
    ids = tok.encode("reasoning</think>" + final) + [tok.eos_token_id]
    parsed = decode_generation(ids, tok)
    assert parsed["reasoning_tokens"] == len("reasoning")
    assert parsed["final_output_tokens"] == len(final)
    assert parsed["total_output_tokens"] == len(ids) - 1
    assert parsed["final_answer"] == "20 kg"
    assert not parsed["parse_errors"]
    assert parsed["generated_token_ids"] == ids
    truncated = decode_generation(tok.encode("unfinished reasoning"), tok)
    assert truncated["reasoning_tokens"] is None
    assert not truncated["final_answer"]


def test_answer_not_extracted_from_thinking():
    p = parse_final('<think><answer>wrong</answer></think><answer>right</answer><evidence>[]</evidence>')
    assert p["final_answer"] == "right"
    assert "invalid_evidence_format" in parse_final('<answer>x</answer><evidence>page1</evidence>')["parse_errors"]
    assert evidence_scores(["a", "a", "unknown"], ["a", "b"])["evidence_f1"] == 0.5


def test_interrupted_tail_and_resume_guards(tmp_path):
    path = tmp_path / "records.jsonl"
    append_jsonl(path, {"x": 1})
    with path.open("ab") as f:
        f.write(b'{"x":')
    assert read_jsonl(path, repair_tail=True) == [{"x": 1}]
    append_jsonl(path, {"x": 2})
    assert len(read_jsonl(path)) == 2
    with path.open("ab") as f:
        f.write(b'invalid\n')
    with pytest.raises(ValueError):
        read_jsonl(path, repair_tail=True)
    meta, rows = fixture_run(tmp_path / "run")
    assert init_run(tmp_path / "run", meta["config"], rows) == meta
    with pytest.raises(ValueError, match="NEW"):
        init_run(tmp_path / "run", {**meta["config"], "responses": 3}, rows)
    assert response_seed("q", 0, 1001) != response_seed("q", 1, 1001)


@pytest.mark.parametrize("writer,value", [(write_json, {"value": float("nan")}),
                                          (write_jsonl, [{"valid": True}, {"value": float("nan")}])])
def test_failed_atomic_write_preserves_existing_file(tmp_path, writer, value):
    path = tmp_path / "saved.json"
    path.write_text("original data\n")
    with pytest.raises(ValueError):
        writer(path, value)
    assert path.read_text() == "original data\n"


def test_latest_records_keeps_variants_separate_and_repairs_interrupted_writes(tmp_path):
    path = tmp_path / "predictions.jsonl"
    legacy = {"question_id": "q1", "sample_id": 0, "status": "error"}
    variant = {**legacy, "example_id": "q1__nearby_2_middle"}
    updated = {**legacy, "status": "ok"}
    write_jsonl(path, [legacy, variant, updated])
    with path.open("ab") as f:
        f.write(b'{"question_id":')
    assert latest_records(path, repair_tail=True) == {("q1", 0): updated,
                                                    (variant["example_id"], 0): variant}
    assert read_jsonl(path) == [legacy, variant, updated]


def test_incomplete_judging_never_becomes_full_accuracy(tmp_path):
    meta, _ = fixture_run(tmp_path)
    p0, p1 = prediction(meta, 0), prediction(meta, 1)
    write_jsonl(tmp_path / "predictions.jsonl", [p0, p1])
    append_jsonl(tmp_path / "judgments.jsonl", {"question_id": "q1", "sample_id": 0,
        "prediction_hash": digest(p0), "correct": True, "completeness": 1.0, "needs_review": False})
    summary = summarize(tmp_path)
    assert summary["overall"]["correctness"] is None
    append_jsonl(tmp_path / "judgments.jsonl", {"question_id": "q1", "sample_id": 1,
        "prediction_hash": digest(p1), "correct": False, "completeness": 0.5, "needs_review": False})
    summary = summarize(tmp_path)
    assert summary["overall"]["correctness"] == 0.5
    assert summary["overall"]["completeness"] == 0.75
    assert summary["overall"]["evidence_f1"] == 1.0


def test_grade_validation_rejects_missing_or_inconsistent_scores():
    expected = [{"question_id": "q1", "sample_id": 0, "required_claims": ["a", "b"]}]
    item = {"question_id": "q1", "sample_id": 0, "correct": True,
            "coverage": [True, False], "material_errors": [], "needs_review": False, "explanation": "x"}
    with pytest.raises(ValueError, match="contradicts"):
        validate_items({"items": [item]}, expected, "grade")
    with pytest.raises(ValueError, match="omitted"):
        validate_items({"items": []}, expected, "grade")


def test_local_judge_resume_and_no_reasoning_leak(tmp_path, monkeypatch):
    meta, _ = fixture_run(tmp_path)
    write_jsonl(tmp_path / "predictions.jsonl", [prediction(meta, 0), prediction(meta, 1)])
    calls = []

    class FakeProvider:
        def __init__(self, *args):
            pass

        def call(self, prompt, schema):
            assert "SECRET_REASONING" not in prompt
            calls.append(prompt)
            items = json.loads(prompt.split("INPUT DATA:\n")[1])["items"]
            if "required_claims" not in items[0]:
                return {"items": [{"question_id": i["question_id"], "claims": ["20 kg"]} for i in items]}
            return {"items": [{"question_id": i["question_id"], "sample_id": i["sample_id"],
                "correct": True, "coverage": [True], "material_errors": [],
                "needs_review": False, "explanation": "Equivalent units"} for i in items]}

    monkeypatch.setattr("tunnel_vision.judge.Provider", FakeProvider)
    args = argparse.Namespace(run_dir=str(tmp_path), dry_run=False, backend="gemini", judge_model="fake",
        judgment_name="primary", claims_cache=str(tmp_path / "claims.jsonl"), limit=None, batch_size=5,
        retries=0, retry_delay=0, timeout=30, request_delay=0, audit_size=30)
    judge(args)
    assert len(calls) == 2  # Claims once, then both response judgments.
    assert summarize(tmp_path)["overall"]["correctness"] == 1
    judge(args)
    assert len(calls) == 2  # Completed results are reused, not rejudged.
    assert len(read_jsonl(tmp_path / "audit_sample.jsonl")) == 2


@pytest.mark.parametrize("variant", ["base", "idis"])
def test_inference_loop_without_gpu(tmp_path, monkeypatch, variant):
    import torch
    from PIL import Image
    from tunnel_vision.infer import main
    tok = Tokenizer()
    row = example()
    write_jsonl(tmp_path / "manifest_input.jsonl", [row])
    image = tmp_path / row["gold_image_paths"][0]
    image.parent.mkdir(parents=True)
    Image.new("RGB", (32, 64), "white").save(image)
    calls = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        tokenizer = tok
        image_processor = argparse.Namespace(merge_size=2)

        def apply_chat_template(self, messages, **kwargs):
            assert "gold_answer" not in json.dumps(messages, default=str)
            assert (IDIS_GUIDANCE in messages[0]["content"][-1]["text"]) == (variant == "idis")
            return "prompt"

        def __call__(self, **kwargs):
            return Inputs(input_ids=torch.tensor([[5, 6]]), image_grid_thw=torch.tensor([[1, 32, 32]]))

    class Model:
        def generate(self, **kwargs):
            calls.append(kwargs)
            text = 'reason</think><answer>20 kg</answer><evidence>["energy/123/page_0001"]</evidence>'
            return torch.tensor([[5, 6] + tok.encode(text) + [1]])

    monkeypatch.setattr("tunnel_vision.infer.load_model", lambda args: (Model(), Processor()))
    monkeypatch.setattr("tunnel_vision.infer.environment", lambda torch: {"mock": True})
    for method in ["manual_seed_all", "synchronize", "reset_peak_memory_stats", "empty_cache"]:
        monkeypatch.setattr(torch.cuda, method, lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 100)
    monkeypatch.setattr("sys.argv", ["infer", "--model-id", "Qwen/Qwen3-VL-8B-Thinking", "--manifest", str(tmp_path / "manifest_input.jsonl"),
        "--data-root", str(tmp_path), "--output-dir", str(tmp_path / "run"),
        "--precision", "fp16", "--responses", "2", "--max-new-tokens", "512",
        "--max-context-tokens", "16384", "--prompt-variant", variant])
    main()
    records = read_jsonl(tmp_path / "run/predictions.jsonl")
    assert len(records) == 2 and all(r["status"] == "ok" for r in records)
    assert records[0]["seed"] != records[1]["seed"]
    assert records[0]["final_answer"] == "20 kg"
    config = json.loads((tmp_path / "run/run.json").read_text())["config"]
    assert config["prompt_variant"] == variant
    assert (IDIS_GUIDANCE in config["prompt_template"]) == (variant == "idis")
    main()
    assert len(calls) == 2
    # Context overflow must be recorded for every response, without dropping pages.
    import sys
    overflow_args = list(sys.argv)
    changed_prompt_args = list(sys.argv)
    changed_prompt_args[changed_prompt_args.index("--prompt-variant") + 1] = "idis" if variant == "base" else "base"
    monkeypatch.setattr(sys, "argv", changed_prompt_args)
    with pytest.raises(ValueError, match="NEW"):
        main()
    overflow_args[overflow_args.index("--output-dir") + 1] = str(tmp_path / "overflow")
    overflow_args[overflow_args.index("--max-context-tokens") + 1] = "513"
    monkeypatch.setattr(sys, "argv", overflow_args)
    with pytest.raises(RuntimeError, match="2 inference failures"):
        main()
    failed = read_jsonl(tmp_path / "overflow/predictions.jsonl")
    assert len(failed) == 2 and all(r["error_type"] == "ContextOverflow" for r in failed)
    assert len(calls) == 2


def test_notebook_mounts_drive_first_and_no_automatic_judge():
    from IPython.core.interactiveshell import InteractiveShell
    shell = InteractiveShell.instance()
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "run_in_colab.ipynb").read_text())
    codes = ["".join(c["source"]) for c in nb["cells"]
             if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    assert "drive.mount" in codes[0]
    for code in codes:
        compile(shell.transform_cell(code), "notebook-cell", "exec")
        assert "tunnel_vision.judge" not in code
    assert "tunnel_vision.judge" not in (root / "run_experiment.sh").read_text()
    assert "MAX_CONTEXT_TOKENS = 16384" in "\n".join(codes)
    assert "PRECISION = 'fp16'" in "\n".join(codes)
    setup = next(code for code in codes if "torch==2.10.0" in code)
    assert "!uv venv --python 3.11 --seed" in setup
    assert "sys.version_info[:2] == (3, 11)" in setup
    assert "[sys.executable, '-m', 'venv'" not in setup
    assert "!pip install --quiet --upgrade uv" in setup
    assert "urllib" not in setup and "https://astral.sh" not in setup


@pytest.mark.parametrize("notebook", ["run_in_colab.ipynb", "train_in_colab.ipynb"])
def test_notebook_stops_if_uv_install_fails(tmp_path, notebook):
    import types
    from IPython.core.interactiveshell import InteractiveShell
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / notebook).read_text())
    source = next("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code" and "torch==2.10.0" in "".join(c["source"]))
    namespace = {"VENV_DIR": tmp_path / "venv"}
    commands = []
    def system(command):
        commands.append(command)
        namespace["_exit_code"] = 1
    namespace["get_ipython"] = lambda: types.SimpleNamespace(system=system)
    with pytest.raises(AssertionError, match="Installing uv failed"):
        exec(compile(InteractiveShell.instance().transform_cell(source), "colab-setup", "exec"), namespace)
    assert commands == ["pip install --quiet --upgrade uv"]


@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("notebook", ["run_in_colab.ipynb", "train_in_colab.ipynb"])
def test_colab_setup_reuses_only_a_working_python311_environment(tmp_path, compatible, notebook):
    import types
    from IPython.core.interactiveshell import InteractiveShell
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / notebook).read_text())
    setup = next("".join(c["source"]) for c in nb["cells"]
                 if c["cell_type"] == "code" and "torch==2.10.0" in "".join(c["source"]))
    bootstrap = setup.split('!"{PYTHON}" -m pip install --upgrade pip')[0]
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").touch()
    commands = []
    namespace = {"VENV_DIR": venv}
    def system(command):
        commands.append(command)
        namespace["_exit_code"] = 1 if ">/dev/null" in command and not compatible else 0
    namespace["get_ipython"] = lambda: types.SimpleNamespace(system=system)
    exec(compile(InteractiveShell.instance().transform_cell(bootstrap), "colab-bootstrap", "exec"), namespace)
    creations = [command for command in commands if command.startswith("uv venv")]
    assert len(creations) == (0 if compatible else 1)
    if creations:
        assert creations[0] == 'uv venv --python 3.11 --seed --clear "{VENV_DIR}"'


def test_unquantized_t4_offload_loader(tmp_path, monkeypatch):
    import sys
    import types
    import torch
    from tunnel_vision.infer import load_model
    captured = {}
    processor = argparse.Namespace(image_processor=argparse.Namespace(patch_size=16, merge_size=2))

    class FakeModel:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            captured.update(kwargs)
            return cls()

        def eval(self):
            pass

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return processor

    module = types.ModuleType("transformers")
    module.AutoProcessor, module.Qwen3VLForConditionalGeneration = FakeProcessor, FakeModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    args = argparse.Namespace(model_id="fake", model_revision="pinned", precision="fp16",
        cpu_offload=True, gpu_weight_memory="10GiB", cpu_weight_memory="8GiB",
        offload_dir=str(tmp_path / "offload"), max_image_tokens=1024, attn_implementation="sdpa")
    load_model(args)
    assert captured["dtype"] == torch.float16
    assert captured["device_map"] == "auto"
    assert "quantization_config" not in captured
    assert captured["max_memory"] == {0: "10GiB", "cpu": "8GiB"}
    assert processor.image_processor.size["longest_edge"] == 1024 * 32 * 32


def test_human_adjudication_preserves_machine_judgment(tmp_path):
    from tunnel_vision.adjudicate import adjudicate
    meta, _ = fixture_run(tmp_path, responses=1)
    p = prediction(meta)
    write_jsonl(tmp_path / "predictions.jsonl", [p])
    j = {"question_id": "q1", "sample_id": 0, "prediction_hash": digest(p), "correct": False,
         "completeness": 0.0, "needs_review": True, "claims": ["20 kg"]}
    write_jsonl(tmp_path / "judgments.jsonl", [j])
    write_jsonl(tmp_path / "audit_sample.jsonl", [{"question_id": "q1", "sample_id": 0,
        "judge": j, "human_correct": True, "human_coverage": [True], "human_notes": "Equivalent units"}])
    adjudicate(tmp_path, tmp_path / "audit_sample.jsonl")
    assert read_jsonl(tmp_path / "judgments.jsonl") == [j]
    assert summarize(tmp_path)["overall"]["correctness"] == 1.0


def test_slurm_submission_is_one_gpu_and_preserves_parameters(tmp_path, monkeypatch):
    import os
    import subprocess
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "bin"
    binary.mkdir()
    fake = binary / "sbatch"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_SBATCH_ARGS"\n')
    fake.chmod(0o755)
    args_file = tmp_path / "args.txt"
    manifest = tmp_path / "baseline manifest.jsonl"
    write_jsonl(manifest, [example()])
    env = {**os.environ, "PATH": str(binary) + ":" + os.environ["PATH"], "TEST_SBATCH_ARGS": str(args_file)}
    subprocess.run(["bash", str(root / "run_experiment.sh"), "--submit", "--account", "test-account",
        "--questions", "50", "--responses", "1", "--run-name", "test_submit",
        "--prompt-variant", "idis", "--manifest", str(manifest),
        "--results-root", str(tmp_path / "results with spaces")], check=True, env=env)
    submitted = args_file.read_text().splitlines()
    assert "--gpus-per-node=1" in submitted and "--account=test-account" in submitted
    assert "--submit" not in submitted
    assert str(root / "run_experiment.sh") in submitted
    assert str(tmp_path / "results with spaces") in submitted
    assert submitted[submitted.index("--prompt-variant") + 1] == "idis"
    assert submitted[submitted.index("--manifest") + 1] == str(manifest)

