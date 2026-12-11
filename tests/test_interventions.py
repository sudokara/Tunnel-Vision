"""CPU checks of interventions and orchestration; never allocate Modal GPUs."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import types

import pytest
import torch
from PIL import Image

from page_masking.data import prepare, select_panel, verify_panel
from page_masking.experiment import make_variants
from reasoning_budget.experiment import budget_rows, generate, handoff, parse_budgets
from tunnel_vision import DATASET_REVISION
from tunnel_vision.common import digest, read_jsonl, write_json, write_jsonl
from tunnel_vision.parsing import decode_generation
from tunnel_vision.runtime import ContextOverflow, load_rows, page_messages


def panel(root, gold_count=1):
    paths = [f"images/energy/1/1_page_{i:04d}.png" for i in range(gold_count + 2)]
    ids = [f"energy/1/page_{i:04d}" for i in range(gold_count + 2)]
    for i, path in enumerate(paths):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16 + 2*i, 32), (30 + i, 40, 50)).save(target)
    return {"question_id": "q", "example_id": "q__nearby_2_middle", "variant_id": "nearby_2_middle",
        "split": "test", "dataset_revision": DATASET_REVISION, "question": "What value?", "gold_answer": "20",
        "context_image_paths": paths, "context_page_ids": ids, "gold_image_paths": paths[1:1+gold_count],
        "gold_page_ids": ids[1:1+gold_count], "source_document_ids": ["energy/1"],
        "source_document_keys": ["1"], "domain": "energy", "answer_type": "table_required"}


@pytest.mark.parametrize("gold_count", [1, 2])
def test_masks_preserve_slots_ids_pixels_dimensions_and_reference(tmp_path, gold_count):
    row = panel(tmp_path, gold_count)
    before = {p: (tmp_path / p).read_bytes() for p in row["context_image_paths"]}
    variants = make_variants([row], tmp_path)
    assert make_variants([row], tmp_path) == variants
    assert len({r["example_id"] for r in variants}) == len(variants)
    for variant in variants:
        assert variant["context_page_ids"] == row["context_page_ids"]
        assert variant["gold_page_ids"] == row["gold_page_ids"] and variant["gold_answer"] == "20"
        for i, path in enumerate(variant["context_image_paths"]):
            with Image.open(tmp_path / path) as actual, Image.open(tmp_path / row["context_image_paths"][i]) as original:
                assert actual.size == original.size
                assert actual.convert("RGB").tobytes() == (Image.new("RGB", original.size, "white").tobytes()
                       if i in variant["masked_page_indices"] else original.convert("RGB").tobytes())
        messages, _ = page_messages(variant, tmp_path, "base")
        prompt = "\n".join(c["text"] for message in messages for c in message["content"] if c["type"] == "text")
        assert "gold_answer" not in prompt and "mask_gold" not in prompt and row["gold_answer"] not in prompt
    masked = next(r for r in variants if r["intervention"] == "mask_gold")
    assert masked["visible_gold_page_ids"] == []
    write_jsonl(tmp_path / "manifest.jsonl", variants)
    assert load_rows(tmp_path / "manifest.jsonl", "test") == variants
    assert all((tmp_path / p).read_bytes() == content for p, content in before.items())


def test_invalid_mask_path_and_modified_cache_are_rejected(tmp_path):
    row = panel(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        make_variants([{**row, "context_image_paths": ["../bad.png"] + row["context_image_paths"][1:]}], tmp_path)
    variants = make_variants([row], tmp_path)
    sham = next(r for r in variants if r["intervention"] == "sham")
    Image.new("RGB", (16, 32), "black").save(tmp_path / sham["context_image_paths"][0])
    with pytest.raises(ValueError, match="modified"):
        make_variants([row], tmp_path)


def test_preparation_rebuilds_only_frozen_pages_and_reuses_completed_data(tmp_path, monkeypatch):
    import page_masking.data as data
    row = panel(tmp_path / "images_root")
    frozen, output = tmp_path / "frozen.jsonl", tmp_path / "prepared"
    write_jsonl(frozen, [row])
    source = [{**row, "longdoc_image_paths": row["context_image_paths"]}]
    calls = []
    monkeypatch.setattr(data, "load_qa", lambda *args: source)
    monkeypatch.setattr(data, "download_images", lambda paths, *args, **kwargs: calls.append(paths))
    prepare(tmp_path / "images_root", output, frozen)
    monkeypatch.setattr(data, "load_qa", lambda *args: pytest.fail("Unexpected second metadata download"))
    prepare(tmp_path / "images_root", output, frozen)
    assert calls == [sorted(row["context_image_paths"])]
    assert read_jsonl(output / "test_manifest.jsonl") == [row]
    with pytest.raises(ValueError, match="gold_answer"):
        verify_panel([{**row, "gold_answer": "wrong"}], source)
    with pytest.raises(ValueError, match="only 1"):
        select_panel([row], 2, [row["variant_id"]])
    with pytest.raises(ValueError, match="every requested"):
        select_panel([row], 1, ["clean"])


def test_budget_variants_and_handoff_cover_natural_forced_and_eos(tmp_path):
    assert parse_budgets("512,2048,8192") == [512, 2048, 8192]
    for bad in ("0,1", "2,2", "abc", ""):
        with pytest.raises(ValueError):
            parse_budgets(bad)
    rows = budget_rows([panel(tmp_path)], [2, 4])
    assert len({r["example_id"] for r in rows}) == 2
    assert rows[0]["context_image_paths"] == rows[1]["context_image_paths"]
    assert handoff([10, 11, 20, 21], [20, 21], [30], {1}) == ([10, 11, 20, 21, 30], [30], 2, "boundary", [10, 11, 20, 21])
    assert handoff([10, 11], [20, 21], [30], {1}) == ([10, 11, 20, 21, 30], [20, 21, 30], 2, "length", [10, 11])
    assert handoff([10, 1], [20, 21], [], {1}) == ([10, 20, 21], [20, 21], 1, "eos_before_boundary", [10])
    with pytest.raises(ValueError, match="continued"):
        handoff([20, 21, 10], [20, 21], [], {1})


@pytest.mark.parametrize("natural", [False, True])
def test_two_phase_generation_reserves_answer_budget_and_counts_real_tokens(monkeypatch, natural):
    class Tokenizer:
        eos_token_id = 1
        def encode(self, text, **kwargs):
            return [ord(c) + 10 for c in text]
        def decode(self, ids, skip_special_tokens=True, **kwargs):
            return "".join(chr(i - 10) if i != 1 else ("" if skip_special_tokens else "<eos>") for i in ids)
    tok = Tokenizer()
    prefix = tok.encode("assistant\n<think>\n")
    thinking = tok.encode("abc" + ("</think>" if natural else ""))
    answer = tok.encode('<answer>20</answer><evidence>[]</evidence>') + [1]
    inputs = {"input_ids": torch.tensor([prefix]), "attention_mask": torch.ones(1, len(prefix), dtype=torch.long),
              "mm_token_type_ids": torch.zeros(1, len(prefix), dtype=torch.long), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    calls = []
    class Model:
        generation_config = argparse.Namespace(eos_token_id=1)
        def generate(self, **kwargs):
            calls.append(kwargs)
            extra = thinking if len(calls) == 1 else answer
            if len(calls) == 1:
                criterion = kwargs["stopping_criteria"][0]
                closed = torch.tensor([prefix + tok.encode("abc</think>")])
                assert criterion(closed, None).tolist() == [True]
                assert criterion(torch.tensor([prefix + tok.encode("abc")]), None).tolist() == [False]
            return torch.cat([kwargs["input_ids"], torch.tensor([extra])], dim=-1)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *args: None)
    args = argparse.Namespace(temperature=.7, top_p=.95, answer_tokens=100, max_context_tokens=1000)
    ids, meta = generate(Model(), argparse.Namespace(tokenizer=tok), inputs, args, 1001, {"reasoning_budget": len(thinking)})
    assert calls[1]["max_new_tokens"] == 100 and calls[0]["max_new_tokens"] == len(thinking)
    assert calls[1]["input_ids"].shape == calls[1]["attention_mask"].shape == calls[1]["mm_token_type_ids"].shape
    assert meta["reasoning_boundary_forced"] is not natural
    assert meta["reasoning_tokens"] == 3 and meta["answer_seed"] == 1002
    assert meta["total_output_tokens"] == len(thinking) + len(answer) - 1
    assert decode_generation(ids, tok)["final_answer"] == "20"
    assert meta["reasoning_generated_token_ids"] == thinking
    args.max_context_tokens = len(prefix) + 2
    with pytest.raises(ContextOverflow):
        generate(Model(), argparse.Namespace(tokenizer=tok), inputs, args, 1001, {"reasoning_budget": len(thinking)})


def test_shared_runner_saves_hook_metadata_and_resumes_without_loading_model(tmp_path, monkeypatch):
    import tunnel_vision.infer as inference
    from tests.test_pipeline import Tokenizer
    row = panel(tmp_path)
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [row])
    args = inference.argument_parser().parse_args(["--manifest", str(manifest), "--data-root", str(tmp_path),
        "--output-dir", str(tmp_path / "results"), "--responses", "1", "--max-new-tokens", "128"])
    args.model_id, args.model_revision = "fixture", "a" * 40
    tok = Tokenizer()
    class Batch(dict):
        def to(self, device): return self
    processor = argparse.Namespace(tokenizer=tok, image_processor=argparse.Namespace(merge_size=2))
    model = argparse.Namespace(generation_config=argparse.Namespace(eos_token_id=1))
    monkeypatch.setattr(inference, "resolve_model", lambda args: None)
    monkeypatch.setattr(inference, "load_model", lambda args: (model, processor))
    monkeypatch.setattr(inference, "environment", lambda torch: {})
    monkeypatch.setattr(inference, "encode", lambda *args: Batch(input_ids=torch.tensor([[2, 3]]),
                        image_grid_thw=torch.tensor([[1, 2, 2]])))
    for method in ("manual_seed_all", "synchronize", "reset_peak_memory_stats", "empty_cache"):
        monkeypatch.setattr(torch.cuda, method, lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    calls = []
    def hook(model, processor, inputs, args, seed, row):
        calls.append(seed)
        ids = tok.encode('abc</think><answer>20</answer><evidence>[]</evidence>') + [1]
        return ids, {"reasoning_budget": 3, "reasoning_boundary_forced": True, "total_output_tokens": 7,
                     "finish_reason": "length"}
    inference.run(args, generator=hook, experiment={"kind": "fixture"})
    saved = read_jsonl(tmp_path / "results/predictions.jsonl")[0]
    assert saved["status"] == "ok" and saved["final_answer"] == "20"
    assert saved["total_output_tokens"] == 7 and saved["finish_reason"] == "length"
    monkeypatch.setattr(inference, "load_model", lambda *args: pytest.fail("Completed run reloaded the model"))
    inference.run(args, generator=hook, experiment={"kind": "fixture"})
    assert len(calls) == 1
    with pytest.raises(ValueError, match="NEW"):
        inference.run(args, generator=hook, experiment={"kind": "changed"})


@pytest.fixture
def modal_app(tmp_path, monkeypatch):
    class ImageBuilder:
        def __getattr__(self, name):
            return lambda *args, **kwargs: self
    class App:
        def __init__(self, *args, **kwargs): self.functions = {}
        def function(self, **kwargs):
            def decorate(fn):
                self.functions[fn.__name__] = kwargs
                fn.remote = fn
                return fn
            return decorate
        def local_entrypoint(self): return lambda fn: fn
    commits = []
    volume = types.SimpleNamespace(reload=lambda: None, commit=lambda: commits.append(True))
    fake = types.SimpleNamespace(App=App, Image=types.SimpleNamespace(debian_slim=lambda **kwargs: ImageBuilder()),
        Volume=types.SimpleNamespace(from_name=lambda *args, **kwargs: volume),
        Secret=types.SimpleNamespace(from_dict=lambda values: values), is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    for name in ("run_on_modal", "page_masking.modal_common"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("page_masking.modal_common")
    module.STORE = tmp_path
    module.DATA_ROOT = tmp_path / "data/source"
    module.DATASET = tmp_path / "data/evaluation"
    row = panel(module.DATA_ROOT)
    write_jsonl(module.DATASET / "test_manifest.jsonl", [row])
    write_json(module.DATASET / "dataset.json", {"status": "complete", "config": {"manifest_hash": digest([row])}})
    yield module, commits
    for name in ("run_on_modal", "page_masking.modal_common"):
        monkeypatch.delitem(sys.modules, name, raising=False)


@pytest.mark.parametrize("kind", ["page_masking", "reasoning_budget"])
def test_modal_uses_shared_data_persists_on_failure_and_never_judges(modal_app, monkeypatch, kind):
    module, commits = modal_app
    calls = []
    monkeypatch.setattr(module, "run_cli", lambda *args: calls.append(args))
    args = (kind, "test", "model", "", 1, "nearby_2_middle", 1, 1001, "bf16", 32768, 1024, 8192, "512,2048", 1024, False)
    module.experiment(*args)
    assert [call[0] for call in calls] == [f"{kind}.experiment", "tunnel_vision.summarize"]
    assert "gpu" not in module.app.functions["prepare"] and module.app.functions["experiment"]["retries"] == 0
    assert commits == [True]
    assert "--adapter" not in calls[0][1]
    assert ("--budgets" in calls[0][1]) == (kind == "reasoning_budget")
    def fail(*args): raise RuntimeError("interrupted")
    monkeypatch.setattr(module, "run_cli", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        module.experiment(*args)
    assert commits == [True, True]
