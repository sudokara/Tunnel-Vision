import json
import re


def subsequence(sequence, needle):
    if not needle:
        return None
    for i in range(len(sequence) - len(needle) + 1):
        if sequence[i:i + len(needle)] == needle:
            return i
    return None


def parse_final(text):
    """Ignore tags mentioned during reasoning; require complete final-answer tags."""
    final = text.rsplit("</think>", 1)[-1]
    answers = re.findall(r"<answer>(.*?)</answer>", final, re.S | re.I)
    evidence = re.findall(r"<evidence>(.*?)</evidence>", final, re.S | re.I)
    errors = []
    answer = answers[-1].strip() if answers else ""
    if not answer:
        errors.append("missing_final_answer")
    page_ids = []
    try:
        page_ids = json.loads(evidence[-1]) if evidence else None
        if not isinstance(page_ids, list) or any(not isinstance(p, str) for p in page_ids):
            raise ValueError("Evidence must be a JSON list of page-ID strings")
    except (ValueError, TypeError):
        page_ids = []
        errors.append("invalid_evidence_format")
    return {"final_answer": answer, "predicted_page_ids": page_ids, "parse_errors": errors}


def decode_generation(token_ids, tokenizer, eos_token_ids=None):
    """Count generated tokens directly, including an open <think> in the chat prefix."""
    ids = list(token_ids)
    eos = tokenizer.eos_token_id if eos_token_ids is None else eos_token_ids
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    terminated = bool(ids and ids[-1] in eos_ids)
    if terminated:
        ids = ids[:-1]
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    boundary = subsequence(ids, closing)
    reasoning_count = None
    answer_count = None
    if boundary is not None:
        reasoning_start = 0
        opening = tokenizer.encode("<think>", add_special_tokens=False)
        if ids[:len(opening)] == opening:
            reasoning_start = len(opening)
        reasoning_count = boundary - reasoning_start
        answer_count = len(ids) - boundary - len(closing)
    raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    # Parse text without EOS/control tokens, but retain the unmodified raw output above.
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if boundary is not None:
        # Some tokenizers classify the reasoning delimiter as a special token.
        text = tokenizer.decode(ids[boundary + len(closing):], skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
    return {
        "raw_output": raw, "generated_token_ids": list(token_ids),
        "total_output_tokens": len(ids), "reasoning_tokens": reasoning_count,
        "final_output_tokens": answer_count, "reasoning_boundary_found": boundary is not None,
        "terminated_with_eos": terminated, **parse_final(text),
    }
