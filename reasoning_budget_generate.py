"""Two-phase generation: bounded thinking, then a separate fixed answer budget.
Ported from a teammate's reasoning_budget/experiment.py -- self-contained logic only
(parse_budgets, budget_rows, handoff, generate). No dependency on the missing
run_on_modal.py / modified tunnel_vision.infer; see run_reasoning_budget.py for the
harness that drives this with our own, unmodified tunnel_vision helpers.
"""


def parse_budgets(value):
    budgets = [int(v) for v in value.split(",")]
    if not budgets or min(budgets) < 1 or len(set(budgets)) != len(budgets):
        raise ValueError("Reasoning budgets must be unique positive integers")
    return budgets


def budget_rows(rows, budgets):
    return [{**row, "example_id": f"{row['example_id']}__budget_{budget}",
             "variant_id": f"{row['variant_id']}__budget_{budget}",
             "parent_variant_id": row["variant_id"], "reasoning_budget": budget}
            for row in rows for budget in budgets]


def handoff(first, closing, separator, eos_ids):
    """Separate sampled and inserted IDs, including natural and premature-EOS stops."""
    from tunnel_vision.parsing import subsequence
    first = list(first)
    boundary = subsequence(first, closing)
    eos = bool(first and first[-1] in eos_ids)
    if boundary is not None:
        if boundary + len(closing) != len(first):
            raise ValueError("Thinking generation continued past its stopping delimiter")
        return first + separator, separator, boundary, "boundary", first
    sampled = first[:-1] if eos else first
    inserted = closing + separator
    return sampled + inserted, inserted, len(sampled), "eos_before_boundary" if eos else "length", sampled


def generate(model, processor, inputs, args, seed, row):
    import random

    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    tokenizer = processor.tokenizer
    prompt_length = inputs["input_ids"].shape[-1]
    prefix_tail = tokenizer.decode(inputs["input_ids"][0, -32:].tolist(), skip_special_tokens=False)
    if "<think>" not in prefix_tail or "</think>" in prefix_tail.rsplit("<think>", 1)[-1]:
        raise ValueError("This experiment requires an open <think> in the model's chat template")
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    if not closing or tokenizer.decode(closing, skip_special_tokens=False) != "</think>":
        raise ValueError("The tokenizer cannot represent the thinking delimiter exactly")
    eos = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    closing_tensor = inputs["input_ids"].new_tensor(closing)

    class EndThinking(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return (input_ids[:, -len(closing):] == closing_tensor).all(dim=-1)

    sampling = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=0,
                    repetition_penalty=1.0, num_return_sequences=1, use_cache=True)
    first_output = model.generate(**inputs, max_new_tokens=row["reasoning_budget"],
                                  stopping_criteria=StoppingCriteriaList([EndThinking()]), **sampling)
    first = first_output[0, prompt_length:].tolist()
    if not first:
        raise ValueError("The thinking phase produced no tokens")
    continuation, inserted, reasoning_count, stop, retained = handoff(first, closing, separator, eos_ids)
    if prompt_length + len(continuation) + args.answer_tokens > args.max_context_tokens:
        from tunnel_vision.runtime import ContextOverflow
        raise ContextOverflow("Thinking plus the reserved answer budget exceeds the context ceiling")
    second_inputs = dict(inputs)
    extra = inputs["input_ids"].new_tensor([continuation])
    second_inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], dim=-1)
    second_inputs["attention_mask"] = torch.ones_like(second_inputs["input_ids"])
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            second_inputs[key] = torch.cat([inputs[key], torch.zeros_like(extra)], dim=-1)
    answer_seed = (seed + 1) % (2**31)
    random.seed(answer_seed)
    torch.manual_seed(answer_seed)
    torch.cuda.manual_seed_all(answer_seed)
    second_output = model.generate(**second_inputs, max_new_tokens=args.answer_tokens, **sampling)
    second_length = second_inputs["input_ids"].shape[-1]
    answer = second_output[0, second_length:].tolist()
    ended = bool(answer and answer[-1] in eos_ids)
    answer_count = len(answer) - int(ended)
    exhausted = stop == "length" and len(first) >= row["reasoning_budget"]
    full = continuation + answer
    return full, {
        "reasoning_budget": row["reasoning_budget"], "answer_budget": args.answer_tokens,
        "reasoning_phase_stop": stop, "reasoning_budget_exhausted": exhausted,
        "reasoning_boundary_forced": stop != "boundary", "inserted_token_ids": inserted,
        "reasoning_generated_token_ids": first, "answer_generated_token_ids": answer,
        "answer_seed": answer_seed, "answer_phase_input_tokens": second_length,
        "answer_budget_exhausted": not ended and len(answer) >= args.answer_tokens,
    }
