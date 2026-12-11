import pytest
from PIL import Image

from midreport.test32.sft_analysis import SFT, generate, paired_effects, transitions


def test_smaller_noise_gap_does_not_imply_higher_noisy_accuracy():
    def panel(clean, noisy):
        return {qid: {"clean": {"correctness": clean, "source_document_ids": [qid]},
                      "noise": {"correctness": noisy}} for qid in ("a", "b")}
    result = paired_effects(panel(1, .5), panel(.5, .4), "correctness", ["noise"], 20)
    assert result["Clean performance"]["mean"] == -.5
    assert result["Noisy performance"]["mean"] == pytest.approx(-.1)
    assert result["Noise-gap reduction"]["mean"] == pytest.approx(.4)
    assert result["Noise-gap reduction"]["ci95"] == pytest.approx([.4, .4])


def test_transitions_are_joint_proportions_not_conditional_rates():
    panel = {"a": {"clean": {"correctness": 1}, "n1": {"correctness": 1}, "n2": {"correctness": 0}},
             "b": {"clean": {"correctness": 0}, "n1": {"correctness": 0}, "n2": {"correctness": 0}}}
    result = transitions(panel, ["n1", "n2"])
    assert result == [[.5, 0], [.25, .25]]
    assert sum(map(sum, result)) == 1


def test_all_sft_figures_keep_failed_outputs_in_cost_and_quality(tmp_path):
    conditions = ["clean", "random_1_beginning", "random_2_beginning", "random_4_beginning",
                  "nearby_2_beginning", "random_2_middle", "random_2_end", "nearby_2_middle", "nearby_2_end"]
    panels = {model: {f"q{q}": {c: {"source_document_ids": [str(q)], "correctness": float(q > 0),
                  "completeness": .5, "evidence_f1": .7, "evidence_precision": .6, "evidence_recall": .8,
                  "evidence_exact": 0, "distractor_cited": float(c != "clean"), "reasoning_tokens": 50,
                  "total_output_tokens": 100, "truncated": 0} for c in conditions} for q in range(3)} for model in SFT}
    failed = panels[SFT[1]]["q0"]["random_2_middle"]
    failed.update(reasoning_tokens=None, total_output_tokens=8192, truncated=1)
    result = generate(panels, {}, tmp_path, repetitions=20)
    assert len(list(tmp_path.glob("*.png"))) == 5
    for file in tmp_path.glob("*.png"):
        with Image.open(file) as image:
            assert image.width > 1000
            image.verify()
    cost = result["output_cost"]
    assert cost["reasoning_tokens"][SFT[0]]["Noisy"]["question_context_pairs"] == 23
    assert cost["reasoning_tokens"][SFT[1]]["Noisy"]["question_context_pairs"] == 23
    assert cost["total_output_tokens"][SFT[1]]["Noisy"]["question_context_pairs"] == 24
    assert cost["total_output_tokens"][SFT[1]]["Noisy"]["mean"] == pytest.approx((8192 + 23*100)/24)
    assert cost["truncated"][SFT[1]]["Noisy"]["mean"] == pytest.approx(1/24)
    assert result["shared_clean_correct_retention"][SFT[0]]["questions"] == 2
    assert result["shared_clean_correct_retention"][SFT[0]]["mean"] == 1
    for shares in result["answer_citation_outcomes"].values():
        assert sum(shares.values()) == pytest.approx(1)
