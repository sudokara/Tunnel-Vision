import pytest

from midreport.test32.compare import context_mean, estimate, generate


def test_noisy_average_and_difference_use_paired_questions():
    panel, reference = {}, {}
    for qid, noisy in (("q1", [0, 1]), ("q2", [.5, .5])):
        variants = {"clean": {"correctness": 1, "source_document_ids": [qid]},
                    "noise1": {"correctness": noisy[0]}, "noise2": {"correctness": noisy[1]}}
        panel[qid] = variants
        reference[qid] = {condition: {**row, "correctness": row["correctness"] - .25}
                          for condition, row in variants.items()}
    assert context_mean(panel["q1"], "correctness", "noisy") == .5
    result = estimate(panel, "correctness", "noisy", 50, reference)
    assert result == {"mean": .25, "ci95": [.25, .25], "n": 2}


def test_comparison_rejects_different_manifests(tmp_path, monkeypatch):
    import midreport.test32.compare as comparison
    variants = {"clean": {"question_id": "q", "correctness": 1, "completeness": 1, "evidence_f1": 1}}
    monkeypatch.setattr(comparison, "load_panel", lambda run: (
        {"responses_needing_review": 0, "human_adjudicated_responses": 1}, [variants]))
    monkeypatch.setattr(comparison, "read_jsonl", lambda path: [str(path)])
    with pytest.raises(ValueError, match="identical question/context manifest"):
        generate(tmp_path, 20)
    assert not list(tmp_path.iterdir())


def test_context_plot_shows_each_model_in_every_category(tmp_path, monkeypatch):
    import midreport.test32.compare as comparison
    conditions = ["clean", "random_1_beginning", "random_2_beginning", "random_4_beginning",
                  "nearby_2_beginning", "random_2_middle", "random_2_end", "nearby_2_middle", "nearby_2_end"]
    panels = {model: {f"q{q}": {condition: {"source_document_ids": [str(q)],
                       **{metric: .1 * (index + 1) + .01 * c for metric in comparison.METRICS}}
                       for c, condition in enumerate(conditions)} for q in range(2)}
              for index, model in enumerate(comparison.MODELS)}

    def check_figure(out, name, figure):
        assert name == "performance_by_context"
        assert len(figure.axes) == 3
        assert [t.get_text() for t in figure.legends[0].get_texts()] == list(comparison.MODELS.values())
        for ax in figure.axes:
            assert len(ax.patches) == 27
            for index in range(3):
                assert [bar.get_height() for bar in ax.patches[index*9:(index+1)*9]] == pytest.approx(
                    [100 * (.1 * (index + 1) + .01 * c) for c in range(9)])
        assert [t.get_text() for t in figure.axes[-1].get_xticklabels()][-1] == "Nearby +2\nGold last"
        comparison.plt.close(figure)

    monkeypatch.setattr(comparison, "save_figure", check_figure)
    comparison.performance_by_context(panels, tmp_path, 20)


def test_overall_comparison_uses_supplied_dpo_aggregates_only(tmp_path, monkeypatch):
    import midreport.test32.compare as comparison
    stats = {model: {context: {metric: {"mean": .5, "ci95": [.4, .6]}
                              for metric in comparison.METRICS} for context in ("clean", "noisy")}
             for model in comparison.MODELS}
    expected = [[40.6, 41.0], [60.4, 58.9], [95.2, 88.7]]
    intervals = [[(.25, .5625), (.2461, .5352)],
                 [(.419, .6972), (.4585, .7165)],
                 [(.9063, .9896), (.8651, .9066)]]
    supplied = comparison.display_stats(stats)["dpo"]
    for metric, scores, limits in zip(comparison.METRICS, expected, intervals):
        for context, value, bounds in zip(("clean", "noisy"), scores, limits):
            assert supplied[context][metric]["mean"] * 100 == pytest.approx(value)
            assert supplied[context][metric]["ci95"] == list(bounds)
    assert "dpo" not in stats and "dpo" not in comparison.MODELS

    def check_figure(out, name, figure):
        assert name == "model_comparison"
        assert [t.get_text() for t in figure.legends[0].get_texts()] == list(comparison.DISPLAY_MODELS.values())
        for ax, values in zip(figure.axes, expected):
            assert len(ax.patches) == 8
            assert [bar.get_height() for bar in ax.patches[-2:]] == pytest.approx(values)
        comparison.plt.close(figure)

    monkeypatch.setattr(comparison, "save_figure", check_figure)
    comparison.overall_results(tmp_path, stats, 32)
    table = (tmp_path / "main_results.tex").read_text()
    assert "DPO & 40.6 & 41.0 & 60.4 & 58.9 & 95.2 & 88.7" in table
    assert comparison.DPO_NOTE in table
