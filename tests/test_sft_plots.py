import json

import pytest
from PIL import Image

from midreport.clean8b_v1.generate import generate, load_panel
from tunnel_vision.common import digest, write_json, write_jsonl


def plot_run(tmp_path, full=False):
    run = tmp_path / "run"
    manifest, predictions, judgments = [], [], []
    for i in range(3):
        conditions = (["clean", "random_1_beginning", "random_2_beginning", "random_4_beginning",
                       "nearby_2_beginning", "random_2_middle", "random_2_end", "nearby_2_middle", "nearby_2_end"]
                      if full else ["clean", "random_2_middle", "nearby_2_middle"])
        for condition in conditions:
            row = {"question_id": f"q{i}", "example_id": f"q{i}__{condition}",
                   "variant_id": condition, "domain": "energy", "answer_type": "text_only",
                   "question_type": "factual_retrieval", "gold_page_ids": ["gold"],
                   "source_document_ids": [f"energy/{i}"], "source_document_keys": [str(i)],
                   "context_page_ids": ["gold"] if condition == "clean" else ["gold", "added"],
                   "num_distractors": 0 if condition == "clean" else int(condition.split("_")[1]),
                   "distractor_type": condition.split("_")[0],
                   "gold_position": "gold_only" if condition == "clean" else condition.split("_")[2]}
            p = {"question_id": row["question_id"], "example_id": row["example_id"], "sample_id": 0,
                 "status": "ok", "final_answer": "Answer", "run_fingerprint": "run",
                 "predicted_page_ids": row["context_page_ids"], "reasoning_tokens": 20 + 10*i,
                 "total_output_tokens": 50, "generation_seconds": 2, "finish_reason": "stop"}
            j = {"question_id": row["question_id"], "example_id": row["example_id"], "sample_id": 0,
                 "prediction_hash": digest(p), "correct": i != 0, "completeness": float(i != 0),
                 "needs_review": i == 1 and condition == "nearby_2_middle"}
            manifest.append(row)
            predictions.append(p)
            judgments.append(j)
    write_json(run / "run.json", {"config": {"responses": 1, "manifest_hash": digest(manifest)},
                                   "run_fingerprint": "run"})
    write_jsonl(run / "manifest.jsonl", manifest)
    write_jsonl(run / "predictions.jsonl", predictions)
    write_jsonl(run / "judgments.jsonl", judgments)
    write_jsonl(run / "human_judgments.jsonl", [{**judgments[0], "correct": True, "completeness": 1.0}])
    return run


def test_sft_plots_use_human_labels_and_same_semantic_cohort(tmp_path, monkeypatch):
    run = plot_run(tmp_path)
    before = (run / "predictions.jsonl").read_bytes()
    summary, panel = load_panel(run)
    assert summary["human_adjudicated_responses"] == 1
    assert panel[0]["clean"]["correctness"] == 1.0
    assert panel[0]["clean"]["human_reviewed"]
    out = tmp_path / "plots"
    from matplotlib.figure import Figure
    titles = []
    original = Figure.savefig

    def capture(figure, *args, **kwargs):
        titles.extend(t.get_text() for t in figure.texts)
        titles.extend(ax.get_title() for ax in figure.axes)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    stats = generate(run, out, bootstrap=20, label="Distractor SFT")
    assert sum(t.startswith("Distractor SFT:") for t in titles) == 4
    assert not any(t.startswith("Clean SFT:") for t in titles)
    assert [r["n"] for r in stats["correctness"]] == [2, 2, 2]
    assert [r["n"] for r in stats["evidence_f1"]] == [3, 3, 3]
    info = json.loads((out / "analysis.json").read_text())
    assert info["model_label"] == "Distractor SFT"
    assert info["semantic_question_ids"] == ["q0", "q2"]
    assert info["responses_needing_review"] == 1
    pngs = list(out.glob("*.png"))
    assert len(pngs) == 4
    for png in pngs:
        with Image.open(png) as image:
            assert image.width > 1000 and image.height > 500
            image.verify()
    assert (run / "predictions.jsonl").read_bytes() == before


def test_sft_plots_reject_stale_labels(tmp_path):
    run = plot_run(tmp_path)
    write_jsonl(run / "human_judgments.jsonl", [{"question_id": "q0", "example_id": "q0__clean",
                                                "sample_id": 0, "prediction_hash": "stale"}])
    with pytest.raises(ValueError, match="Stale judgment"):
        load_panel(run)


def test_full_test_panel_plots_all_nine_conditions(tmp_path):
    run = plot_run(tmp_path, full=True)
    test_run = run.with_name("test_q32_r1_t8192")
    run.rename(test_run)
    out = tmp_path / "test-plots"
    stats = generate(test_run, out, bootstrap=20, label="Frozen base")
    assert len(stats["evidence_f1"]) == 9
    info = json.loads((out / "analysis.json").read_text())
    assert info["evaluation"] == "Test subset"
    assert len(info["conditions"]) == 9
    assert all(len(q) == 9 for q in info["questions"])
    assert len(list(out.glob("*.png"))) == 4


def test_missing_reasoning_boundary_only_excludes_that_reasoning_pair(tmp_path):
    run = plot_run(tmp_path)
    from tunnel_vision.common import read_jsonl
    predictions = read_jsonl(run / "predictions.jsonl")
    predictions[4]["reasoning_tokens"] = None
    judgments = read_jsonl(run / "judgments.jsonl")
    judgments[4]["prediction_hash"] = digest(predictions[4])
    write_jsonl(run / "predictions.jsonl", predictions)
    write_jsonl(run / "judgments.jsonl", judgments)
    out = tmp_path / "plots"
    generate(run, out, bootstrap=20)
    info = json.loads((out / "analysis.json").read_text())
    assert info["missing_reasoning_responses"] == 1
    assert info["reasoning_pairs"] == {"random_2_middle": 2, "nearby_2_middle": 3}
    assert info["unique_questions"] == 3
    assert all(r["n"] == 3 for r in info["metrics"]["evidence_f1"])
