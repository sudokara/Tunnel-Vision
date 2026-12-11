"""CPU checks of shared image inputs, SFT/DPO losses, references, and variant judging."""
import argparse
import json
import math

import pytest
import torch
from PIL import Image

from tunnel_vision.common import digest, read_jsonl, write_jsonl
from tunnel_vision.runtime import (ContextOverflow, completion_logps, encode, load_rows,
                                  page_messages, resolve_model)
from tunnel_vision.train import Collator, objective, reference_scores, validate_data


class Tokenizer:
    eos_token = "~"
    eos_token_id = ord("~")

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


class Batch(dict):
    def to(self, device):
        return self


class Processor:
    tokenizer = Tokenizer()
    image_processor = argparse.Namespace(merge_size=2)

    def apply_chat_template(self, messages, **kwargs):
        texts = "\n".join(c["text"] for c in messages[0]["content"] if c["type"] == "text")
        return texts + "<|im_start|>assistant\n<think>\n"

    def __call__(self, text, images, **kwargs):
        return Batch(input_ids=torch.tensor([self.tokenizer.encode(text[0])]),
                     image_grid_thw=torch.tensor([[1, 2, 2] for _ in images]))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(256, 8)
        self.head = torch.nn.Linear(8, 256)

    def forward(self, input_ids, logits_to_keep, **kwargs):
        return argparse.Namespace(logits=self.head(self.embedding(input_ids)[:, logits_to_keep]))


@pytest.fixture
def inputs(tmp_path):
    paths = [f"images/energy/1/1_page_{i:04d}.png" for i in (1, 2, 3)]
    for path, color in zip(paths, ("red", "green", "blue")):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 32), color).save(target)
    row = {"question_id": "q1", "example_id": "q1__nearby_2_middle", "split": "train", "question": "What value?",
           "gold_answer": "SECRET_REFERENCE", "gold_image_paths": [paths[1]], "gold_page_ids": ["energy/1/page_0002"],
           "context_image_paths": paths, "context_page_ids": [f"energy/1/page_{i:04d}" for i in (1, 2, 3)],
           "source_document_ids": ["energy/1"], "source_document_keys": ["1"], "domain": "energy",
           "answer_type": "table_required", "question_type": "factual_retrieval", "variant_id": "nearby_2_middle",
           "num_distractors": 2, "distractor_type": "nearby", "gold_position": "middle"}
    answer = '<answer>20 kg</answer><evidence>["energy/1/page_0002"]</evidence>'
    row.update(target=answer, chosen=answer, rejected=answer.replace("20 kg", "30 kg"))
    args = argparse.Namespace(data_root=tmp_path, prompt_variant="base", max_context_tokens=4096,
                              max_new_tokens=512, mode="sft", precision="bf16", output_dir=tmp_path / "run")
    args.output_dir.mkdir()
    return row, args, Processor()


def test_shared_inputs_preserve_all_pages_and_hide_labels(inputs):
    row, args, processor = inputs
    messages, images = page_messages(row, args.data_root, "base")
    assert len(images) == 3 and images[0].getpixel((0, 0)) == (255, 0, 0)
    text = processor.apply_chat_template(messages)
    assert "SECRET_REFERENCE" not in text and "nearby_2_middle" not in text
    assert all(p in text for p in row["context_page_ids"])
    with pytest.raises(ValueError, match="escapes"):
        page_messages({**row, "context_image_paths": ["../escape.png"]}, args.data_root, "base")


def test_answer_only_masks_prompt_and_does_not_supervise_thinking_close(inputs):
    row, args, processor = inputs
    batch = encode(row, processor, args, row["target"])
    start = batch["completion_start"]
    prefix = processor.tokenizer.decode(batch["input_ids"][0, :start].tolist())
    supervised = processor.tokenizer.decode(batch["input_ids"][0, start:].tolist())
    assert prefix.endswith("<think>\n</think>\n\n")
    assert supervised == row["target"] + processor.tokenizer.eos_token
    traced = encode(row, processor, args, "<think>reason</think>" + row["target"])
    full = processor.tokenizer.decode(traced["input_ids"][0].tolist())
    assert full.count("<think>") == 1 and "reason</think>" in full
    args.max_context_tokens = 8
    with pytest.raises(ContextOverflow):
        encode(row, processor, args, row["target"])


def test_sft_and_dpo_losses_update_parameters_in_the_right_direction(inputs):
    row, args, processor = inputs
    torch.manual_seed(42)
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = Collator(processor, args)([row])
    logp, tokens = completion_logps(model, batch["chosen"])
    loss = objective(model, batch, "sft", 0.1)
    assert torch.allclose(loss, -logp/tokens)
    before = float(loss.detach())
    loss.backward()
    optimizer.step()
    assert float(objective(model, batch, "sft", 0.1).detach()) < before
    args.mode = "dpo"
    chosen = encode(row, processor, args, row["chosen"])
    rejected = encode(row, processor, args, row["rejected"])
    margin = float((completion_logps(model, chosen)[0] - completion_logps(model, rejected)[0]).detach())
    pair = Collator(processor, args, {row["example_id"]: margin})([row])
    optimizer.zero_grad()
    loss = objective(model, pair, "dpo", 0.1)
    assert math.isclose(float(loss.detach()), math.log(2), rel_tol=1e-6)
    loss.backward()
    optimizer.step()
    assert float(objective(model, pair, "dpo", 0.1).detach()) < math.log(2)


def test_reference_is_cached_before_updates_and_reused(inputs, monkeypatch):
    row, args, processor = inputs
    model = TinyModel()
    result = reference_scores(model, processor, [row], args, "sft-snapshot")
    saved = read_jsonl(args.output_dir / "reference_logps.jsonl")
    assert len(saved) == 1 and not any(p.grad is not None for p in model.parameters())
    monkeypatch.setattr(model, "forward", lambda **kwargs: pytest.fail("Reference was recomputed"))
    assert reference_scores(model, processor, [row], args, "sft-snapshot") == result
    with pytest.raises(ValueError, match="reference cache"):
        reference_scores(model, processor, [row], args, "different-sft")


def test_trainer_evaluation_calls_the_shared_loss(inputs, tmp_path):
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("Run Trainer integration in the pinned training environment")
    from transformers import Trainer, TrainingArguments
    row, args, processor = inputs

    class TestTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = objective(model, inputs, "sft", 0.1)
            return (loss, {"loss": loss.detach()}) if return_outputs else loss

    settings = TrainingArguments(output_dir=str(tmp_path / "trainer"), use_cpu=True, report_to="none",
                                 remove_unused_columns=False, prediction_loss_only=True, per_device_eval_batch_size=1)
    trainer = TestTrainer(model=TinyModel(), args=settings, eval_dataset=[row], data_collator=Collator(processor, args))
    trainer.model_accepts_loss_kwargs = False
    assert math.isfinite(trainer.evaluate()["eval_loss"])


def test_training_rejects_leakage_and_mixed_dpo_formats(inputs):
    row, args, _ = inputs
    validation = {**row, "split": "val", "source_document_ids": ["finance/1"]}
    with pytest.raises(ValueError, match="overlap"):
        validate_data([row], [validation], args)
    validation["source_document_ids"] = ["finance/2"]
    args.mode = "dpo"
    with pytest.raises(ValueError, match="both include reasoning"):
        validate_data([{**row, "chosen": "reason</think>" + row["chosen"]}], [validation], args)


def test_adapter_selects_its_base_model_and_rejects_a_wrong_override(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-VL-2B-Thinking", "revision": "a"*40}))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fixture")
    args = argparse.Namespace(adapter=tmp_path, model_id=None, model_revision=None)
    resolve_model(args)
    assert args.model_id == "Qwen/Qwen3-VL-2B-Thinking" and args.model_revision == "a"*40
    with pytest.raises(ValueError, match="mismatch"):
        resolve_model(argparse.Namespace(adapter=tmp_path, model_id="Qwen/Qwen3-VL-8B-Thinking", model_revision=None))


def test_real_qwen_lora_sft_then_dpo_on_cpu(inputs, monkeypatch):
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("Real adapter integration needs the pinned training environment")
    peft = pytest.importorskip("peft")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from tunnel_vision import MODEL_ID
    from tunnel_vision.train import run
    row, base_args, _ = inputs
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    class PixelProcessor(Processor):
        def apply_chat_template(self, messages, **kwargs):
            n = sum(c["type"] == "image" for c in messages[0]["content"])
            return "".join(chr(i) for i in (250, 251, 252)) * n + super().apply_chat_template(messages, **kwargs)

        def __call__(self, text, images, **kwargs):
            batch = super().__call__(text, images, **kwargs)
            batch.update(attention_mask=torch.ones_like(batch["input_ids"]),
                         mm_token_type_ids=(batch["input_ids"] == 251).long(), pixel_values=torch.ones((4*len(images), 24)))
            return batch

        def save_pretrained(self, path):
            pass

    def load(args, trainable=False):
        torch.manual_seed(0)
        config = Qwen3VLConfig(text_config=dict(vocab_size=256, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            rope_parameters={"rope_type": "default", "rope_theta": 10000., "mrope_section": [1, 1, 2]}),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=2,
                spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=16, num_position_embeddings=16,
                deepstack_visual_indexes=[0]), image_token_id=251, video_token_id=253,
            vision_start_token_id=250, vision_end_token_id=252)
        config._attn_implementation = "eager"
        config._name_or_path = MODEL_ID
        model = Qwen3VLForConditionalGeneration(config)
        if args.adapter:
            model = peft.PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        return model, PixelProcessor()

    settings = transformers.TrainingArguments
    def cpu_settings(**kwargs):
        kwargs.update(use_cpu=True, bf16=False, fp16=False, disable_tqdm=True)
        return settings(**kwargs)
    monkeypatch.setattr(transformers, "TrainingArguments", cpu_settings)
    monkeypatch.setattr("tunnel_vision.train.load_model", load)
    validation = {**row, "question_id": "q2", "example_id": "q2__nearby_2_middle", "split": "val",
                  "source_document_ids": ["energy/2"], "source_document_keys": ["2"]}
    for field in ("context_image_paths", "gold_image_paths"):
        validation[field] = [p.replace("/1/1_", "/2/2_") for p in row[field]]
        for original, target in zip(row[field], validation[field]):
            path = base_args.data_root / target
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes((base_args.data_root / original).read_bytes())
    for field in ("context_page_ids", "gold_page_ids"):
        validation[field] = [p.replace("/1/", "/2/") for p in row[field]]
    for field in ("target", "chosen", "rejected"):
        validation[field] = row[field].replace("/1/", "/2/")
    train_file, eval_file = base_args.data_root / "train.jsonl", base_args.data_root / "val.jsonl"
    write_jsonl(train_file, [row])
    write_jsonl(eval_file, [validation])
    args = argparse.Namespace(**{**vars(base_args), "train_file": train_file, "eval_file": eval_file,
        "model_id": None, "model_revision": None, "adapter": None, "precision": "bf16", "rank": 2,
        "max_image_tokens": 128, "attn_implementation": "sdpa", "epochs": 1, "max_steps": 2,
        "gradient_accumulation_steps": 1, "learning_rate": 1e-3, "beta": 0.1, "eval_steps": 1,
        "seed": 42, "resume": None, "dry_run": False, "output_dir": base_args.data_root / "sft"})
    run(args)
    assert (args.output_dir / "adapter_model.safetensors").is_file()
    assert json.loads((args.output_dir / "completed.json").read_text())["steps"] == 2
    from safetensors.torch import load_file
    uninterrupted = load_file(args.output_dir / "adapter_model.safetensors")
    args.resume = args.output_dir / "checkpoint-1"
    run(args)
    resumed = load_file(args.output_dir / "adapter_model.safetensors")
    assert all(torch.allclose(value, resumed[name], atol=1e-7) for name, value in uninterrupted.items())
    args.resume, args.max_steps = None, 1
    args.mode, args.adapter, args.output_dir = "dpo", args.output_dir, base_args.data_root / "dpo"
    run(args)
    assert len(read_jsonl(args.output_dir / "reference_logps.jsonl")) == 2
    assert (args.output_dir / "adapter_model.safetensors").is_file()
    assert json.loads((args.output_dir / "completed.json").read_text())["best_eval_loss"] is not None


def test_variants_have_separate_predictions_judgments_and_metrics(inputs, monkeypatch):
    from tunnel_vision.infer import main
    from tunnel_vision.judge import judge
    from tunnel_vision.summarize import summarize
    row, args, processor = inputs
    clean = {**row, "example_id": "q1__clean", "variant_id": "clean", "context_image_paths": row["gold_image_paths"],
             "context_page_ids": row["gold_page_ids"], "num_distractors": 0, "distractor_type": "clean"}
    manifest = args.data_root / "manifest.jsonl"
    write_jsonl(manifest, [clean, row])
    assert len(load_rows(manifest)) == 2
    calls = []

    class Model:
        def generate(self, input_ids, **kwargs):
            calls.append(kwargs["image_grid_thw"].shape[0])
            target = row["target"]
            if kwargs["image_grid_thw"].shape[0] == 3:
                target = target.replace('["energy/1/page_0002"]', '["energy/1/page_0002","energy/1/page_0001","unknown"]')
            text = 'SECRET_REASONING</think>' + target + '~'
            return torch.tensor([input_ids[0].tolist() + processor.tokenizer.encode(text)])

    monkeypatch.setattr("tunnel_vision.infer.load_model", lambda args: (Model(), processor))
    monkeypatch.setattr("tunnel_vision.infer.environment", lambda torch: {})
    for method in ("manual_seed_all", "synchronize", "reset_peak_memory_stats", "empty_cache"):
        monkeypatch.setattr(torch.cuda, method, lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr("sys.argv", ["infer", "--model-id", "Qwen/Qwen3-VL-8B-Thinking", "--manifest", str(manifest), "--data-root", str(args.data_root),
        "--output-dir", str(args.output_dir), "--responses", "1", "--max-context-tokens", "4096", "--max-new-tokens", "512"])
    main()
    main()
    assert calls == [1, 3]
    predictions = read_jsonl(args.output_dir / "predictions.jsonl")
    assert len(predictions) == 2 and len({p["example_id"] for p in predictions}) == 2
    requests = []

    class Provider:
        def __init__(self, *args):
            pass

        def call(self, prompt, schema):
            requests.append(prompt)
            assert "SECRET_REASONING" not in prompt and "nearby_2_middle" not in prompt
            items = json.loads(prompt.split("INPUT DATA:\n")[1])["items"]
            if "required_claims" not in items[0]:
                return {"items": [{"question_id": i["question_id"], "claims": ["20 kg"]} for i in items]}
            return {"items": [{"question_id": i["question_id"], "sample_id": i["sample_id"], "correct": True,
                               "coverage": [True], "material_errors": [], "needs_review": False, "explanation": "ok"} for i in items]}

    monkeypatch.setattr("tunnel_vision.judge.Provider", Provider)
    judge(argparse.Namespace(run_dir=args.output_dir, dry_run=False, backend="gemini", judge_model="fixture",
        judgment_name="primary", claims_cache=str(args.data_root / "claims.jsonl"), limit=None, batch_size=5,
        retries=0, retry_delay=0, timeout=30, request_delay=0, audit_size=30))
    assert len(requests) == 2  # One checklist for the underlying question, then both variants.
    assert len(read_jsonl(args.output_dir / "judgments.jsonl")) == 2
    summary = summarize(args.output_dir)
    assert set(summary["by_condition"]) == {"clean", "nearby_2_middle"}
    assert all(c["correctness"] == 1 for c in summary["by_condition"].values())
    assert summary["by_condition"]["nearby_2_middle"]["evidence_f1"] == 0.5
    assert summary["by_condition"]["nearby_2_middle"]["distractor_cited"] == 1
    assert summary["by_condition"]["nearby_2_middle"]["invalid_cited"] == 1
    from tunnel_vision.adjudicate import adjudicate
    audit = read_jsonl(args.output_dir / "audit_sample.jsonl")
    item = next(r for r in audit if r["example_id"] == clean["example_id"])
    item.update(human_correct=False, human_coverage=[False], human_notes="Fixture correction")
    write_jsonl(args.output_dir / "human_review.jsonl", [item])
    adjudicate(args.output_dir, args.output_dir / "human_review.jsonl")
    assert summarize(args.output_dir)["by_condition"]["clean"]["correctness"] == 0
    bad = [{**predictions[0], "status": "error", "error_type": "FileNotFoundError"}, predictions[1]]
    write_jsonl(args.output_dir / "predictions.jsonl", bad)
    assert summarize(args.output_dir)["by_condition"]["clean"]["correctness"] is None
