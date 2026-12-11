"""Single-GPU LoRA SFT or DPO with shared Qwen3-VL inputs. Never invokes judging."""
import argparse
import json
import math
import time
from pathlib import Path

from . import MODEL_ID
from .common import append_jsonl, digest, example_id, exclusive_lock, read_jsonl, write_json
from .runtime import (adapter_fingerprint, completion_logps, encode, environment,
                      load_model, load_rows, model_arguments, resolve_model)


def validate_data(train, validation, args):
    documents = lambda rows: {d.rsplit("/", 1)[-1] for r in rows for d in r["source_document_ids"]}
    if documents(train) & documents(validation):
        raise ValueError("Training and validation source PDFs overlap")
    fields = ("chosen", "rejected") if args.mode == "dpo" else ("target",)
    root = args.data_root.resolve()
    for row in train + validation:
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError(f"Missing {fields} for {example_id(row)}")
        if args.mode == "dpo" and (("</think>" in row["chosen"]) != ("</think>" in row["rejected"])):
            raise ValueError("DPO responses must both include reasoning or both be final-answer-only")
        if args.mode == "dpo":
            target = row.get("preference_target", 1.0)
            if isinstance(target, bool) or target not in (0.5, 1.0):
                raise ValueError(f"Invalid DPO preference target for {example_id(row)}")
        for relative in row.get("context_image_paths", row["gold_image_paths"]):
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing/unsafe image: {relative}; finish dataset downloading first")


class Collator:
    def __init__(self, processor, args, reference=None):
        self.processor, self.args, self.reference = processor, args, reference

    def __call__(self, rows):
        # shortcut: microbatch one keeps variable-page VLM batching simple; use gradient accumulation.
        if len(rows) != 1:
            raise ValueError("Use microbatch size one")
        row = rows[0]
        chosen = row["chosen"] if self.args.mode == "dpo" else row["target"]
        result = {"chosen": encode(row, self.processor, self.args, chosen), "return_loss": True}
        if self.args.mode == "dpo":
            result["rejected"] = encode(row, self.processor, self.args, row["rejected"])
            result["reference_margin"] = self.reference[example_id(row)]
            result["preference_target"] = row.get("preference_target", 1.0)
        return result


def objective(model, inputs, mode, beta):
    import torch.nn.functional as F
    chosen, tokens = completion_logps(model, inputs["chosen"])
    if mode == "sft":
        return -chosen / tokens
    rejected, _ = completion_logps(model, inputs["rejected"])
    margin = beta * (chosen - rejected - inputs["reference_margin"])
    if inputs.get("preference_target", 1.0) == 0.5:
        return -0.5 * (F.logsigmoid(margin) + F.logsigmoid(-margin))
    return -F.logsigmoid(margin)


def reference_scores(model, processor, rows, args, fingerprint):
    import torch
    path = args.output_dir / "reference_logps.jsonl"
    saved = read_jsonl(path, repair_tail=True)
    if any(r["reference_fingerprint"] != fingerprint for r in saved):
        raise ValueError("DPO reference cache does not match the starting SFT adapter")
    reference = {r["example_id"]: r["chosen_logp"] - r["rejected_logp"] for r in saved}
    model.eval()
    device = next(model.parameters()).device
    for row in rows:
        key = example_id(row)
        if key in reference:
            continue
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda",
                dtype=torch.bfloat16 if args.precision == "bf16" else torch.float16):
            scores = []
            for name in ("chosen", "rejected"):
                batch = encode(row, processor, args, row[name])
                batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
                value, _ = completion_logps(model, batch)
                scores.append(float(value))
            append_jsonl(path, {"example_id": key, "chosen_logp": scores[0], "rejected_logp": scores[1],
                               "reference_fingerprint": fingerprint})
            reference[key] = scores[0] - scores[1]
        print(f"Cached DPO reference {len(reference)}/{len(rows)}", flush=True)
    return reference


def run(args):
    train, validation = load_rows(args.train_file, "train"), load_rows(args.eval_file, "val")
    validate_data(train, validation, args)
    if args.mode == "dpo" and not args.adapter:
        raise ValueError("DPO requires --adapter pointing to the starting SFT checkpoint")
    if args.mode == "sft" and args.adapter:
        raise ValueError("SFT starts from the base model; use --resume to continue an SFT run")
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "training_rows": len(train), "validation_rows": len(validation),
                          "training_questions": len({r["question_id"] for r in train}),
                          "max_context_pages": max(len(r.get("context_image_paths", r["gold_image_paths"])) for r in train + validation),
                          "model_id": args.model_id or MODEL_ID, "images_present": True,
                          "note": "No model loaded; token lengths and VRAM still require a GPU smoke run."}, indent=2))
        return
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    resolve_model(args)
    env = environment(torch)
    if args.adapter:
        args.rank = json.loads((args.adapter / "adapter_config.json").read_text())["r"]
    if args.resume and (args.resume.resolve().parent != args.output_dir.resolve() or
                        not (args.resume / "trainer_state.json").is_file()):
        raise ValueError("Resume must point to an original checkpoint-N inside --output-dir")
    set_seed(args.seed)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("resume", "dry_run")}
    config.update(train_hash=digest(train), eval_hash=digest(validation), initial_adapter_hash=adapter_fingerprint(args.adapter),
                  training_libraries={k: env["packages"][k] for k in ("torch", "torchvision", "transformers", "accelerate", "peft")},
                  implementation_hash=digest({name: Path(__file__).with_name(name).read_text()
                                              for name in ("train.py", "runtime.py", "prompts.py", "common.py")}))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.output_dir / ".training.lock"):
        path = args.output_dir / "training.json"
        if path.exists():
            if json.loads(path.read_text())["fingerprint"] != digest(config):
                raise ValueError("Training configuration changed. Choose a NEW --output-dir.")
            if not args.resume and ((args.output_dir / "completed.json").exists() or list(args.output_dir.glob("checkpoint-*"))):
                raise ValueError("Training run already exists; use --resume CHECKPOINT or a new output directory")
        elif args.resume:
            raise ValueError("Resume must use the original training output directory")
        elif any(p.name != ".training.lock" for p in args.output_dir.iterdir()):
            raise ValueError("Training output directory is not empty")
        write_json(path, {"config": config, "fingerprint": digest(config), "environment": env})
        started = time.monotonic()
        model, processor = load_model(args, trainable=True)
        if not args.adapter:
            model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2*args.rank, lora_dropout=0,
                target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$",
                task_type="CAUSAL_LM", revision=args.model_revision))
        if any(p.requires_grad and ("lora_" not in n or "language_model" not in n) for n, p in model.named_parameters()):
            raise ValueError("Only language-model LoRA parameters may be trainable")
        model.print_trainable_parameters()
        model.config.use_cache = False
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0
        reference = reference_scores(model, processor, train + validation, args, digest(config)) if args.mode == "dpo" else None

        class LoRATrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                loss = objective(model, inputs, args.mode, args.beta)
                return (loss, {"loss": loss.detach()}) if return_outputs else loss

        # Nested completion batches use our loss for both training and validation.
        settings = TrainingArguments(output_dir=str(args.output_dir), num_train_epochs=args.epochs,
            max_steps=args.max_steps, per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
            bf16=args.precision == "bf16", fp16=args.precision == "fp16", optim="adamw_torch",
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="steps", eval_steps=args.eval_steps, save_strategy="steps", save_steps=args.eval_steps,
            save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            logging_steps=1, report_to="none", remove_unused_columns=False,
            prediction_loss_only=True, label_names=[], dataloader_num_workers=0, seed=args.seed, data_seed=args.seed)
        trainer = LoRATrainer(model=model, args=settings, train_dataset=train, eval_dataset=validation,
                             data_collator=Collator(processor, args, reference))
        trainer.model_accepts_loss_kwargs = False
        result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
        trainer.save_model(str(args.output_dir))
        processor.save_pretrained(args.output_dir)
        write_json(args.output_dir / "completed.json", {"fingerprint": digest(config), "steps": trainer.state.global_step,
                   "best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
                   "wall_seconds": time.monotonic() - started, "train_metrics": result.metrics})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--mode", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Use 2 for a GPU smoke run")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Original checkpoint-N directory")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in
           (args.rank, args.epochs, args.gradient_accumulation_steps, args.learning_rate, args.beta, args.eval_steps)):
        parser.error("Training settings must be positive")
    if args.max_context_tokens < 1 or args.max_image_tokens < 128 or args.max_steps == 0 or args.max_steps < -1:
        parser.error("Invalid token/step limits")
    run(args)


if __name__ == "__main__":
    main()
