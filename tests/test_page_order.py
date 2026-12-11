from copy import deepcopy

import pytest

from midreport.test32 import page_order
from tunnel_vision.common import write_json, write_jsonl


def fixtures():
    manifest, predictions, panel = [], {}, {}
    for q in range(3):
        qid = f"q{q}"
        panel[qid] = {"clean": {"source_document_ids": [qid]}}
        gold, added = [f"{qid}/g1", f"{qid}/g2"], [f"{qid}/d1", f"{qid}/d2"]
        orders = [gold + added, added[:1] + gold + added[1:], added + gold]
        for kind in page_order.KINDS:
            for i, (position, order) in enumerate(zip(page_order.POSITIONS, orders)):
                variant = f"{kind}_2_{position}"
                row = {"question_id": qid, "example_id": qid+"__"+variant, "variant_id": variant,
                       "question": "Question", "gold_answer": "Reference", "dataset_revision": "revision",
                       "source_document_keys": [qid], "gold_page_ids": gold, "context_page_ids": order,
                       "context_image_paths": [p+".png" for p in order]}
                manifest.append(row)
                predictions[(row["example_id"], 0)] = {"question_id": qid, "example_id": row["example_id"],
                    "sample_id": 0, "status": "ok", "seed": q, "input_tokens": 128, "visual_tokens": 96,
                    "final_answer": "Identical answer",
                    "predicted_page_ids": [gold[0], added[0]] if i != 1 else [added[0], gold[0]]}
                panel[qid][variant] = {"correctness": float(i == q), "completeness": float(i == q),
                    "evidence_f1": .5, "distractor_cited": 1}
    return manifest, predictions, panel


def test_order_controls_allow_multiple_gold_pages():
    manifest, predictions, _ = fixtures()
    cases = page_order.order_cases(manifest, predictions)
    assert len(cases) == 6
    assert cases[("q0", "random")]["gold"] == ["q0/g1", "q0/g2"]


@pytest.mark.parametrize("change", ["page", "image", "seed", "length", "answer"])
def test_order_controls_reject_changed_content_or_seed(change):
    manifest, predictions, _ = fixtures()
    row = manifest[1]
    if change == "page":
        row["context_page_ids"][-1] = "different/donor"
    elif change == "image":
        row["context_image_paths"][-1] = "different.png"
    elif change == "seed":
        predictions[(row["example_id"], 0)]["seed"] += 1
    elif change == "length":
        predictions[(row["example_id"], 0)]["input_tokens"] += 1
    else:
        row["gold_answer"] = "Different reference"
    with pytest.raises(ValueError):
        page_order.order_cases(manifest, predictions)


def test_middle_contrast_compares_both_edges():
    result = page_order.contrasts([{"f1": .2}, {"f1": .5}, {"f1": .6}], "f1")
    assert result == pytest.approx({"middle_minus_edges": .1, "last_minus_first": .4})


def test_flat_aggregate_can_hide_question_flips_and_citation_order_is_ignored(tmp_path, monkeypatch):
    manifest, predictions, panel = fixtures()
    monkeypatch.setattr(page_order, "ROOT", tmp_path)
    panels = {m: deepcopy(panel) for m in page_order.MODELS}
    monkeypatch.setattr(page_order, "load_models", lambda: (panels, {m: {} for m in panels}))
    for model in panels:
        root = tmp_path / "downloads/test32" / model / "test_q32_r1_t8192"
        write_json(root / "run.json", {"config": {"responses": 1, "adapter": model}})
        write_jsonl(root / "manifest.jsonl", manifest)
        write_jsonl(root / "predictions.jsonl", list(predictions.values()))
    out = tmp_path / "plots"
    result = page_order.generate(out, repetitions=20)
    record = result["models"]["clean8b_v1"]["random"]
    assert record["means"]["correctness"] == pytest.approx([1/3]*3)
    assert record["correctness_changed"]["mean"] == 1
    assert record["citation_set_changed"]["mean"] == 0
    assert record["correctness_pattern_counts"] == {"always_correct": 0, "always_wrong": 0, "changes": 3}
    assert result["identical_answer_score_disagreements"]
    assert len(list(out.glob("*.png"))) == 3
    assert len(list(out.glob("*.tex"))) == 2
    assert (out / "changed_questions.jsonl").exists()
