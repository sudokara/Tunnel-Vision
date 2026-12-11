"""Add the guided prompt to the matched panel in GenAI Project Slides, slide 7."""
import os

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(os.environ.get("TUNNEL_VISION_PROJECT", Path(__file__).resolve().parents[2]))
OUTPUT = ROOT / "outputs/document_guided_evaluation"
DOWNLOADS = Path(os.environ.get("TUNNEL_VISION_INPUTS", Path.home() / "Downloads"))
DPO = ROOT / "outputs/modal_dpo_test32_judged/dpo/adjudicated"


def indexed(path, key="example_id"):
    with path.open() as file:
        rows = [json.loads(line) for line in file if line.strip()]
    result = {row[key]: row for row in rows}
    assert len(rows) == len(result), path
    return result


panel = indexed(DOWNLOADS / "testing/test_manifest.jsonl")
manifest = indexed(OUTPUT / "manifest.jsonl")
judgments = indexed(OUTPUT / "judgments.jsonl")
metrics = indexed(OUTPUT / "response_metrics.jsonl")
checks = indexed(DOWNLOADS / "testing/reference_claims.jsonl", "question_id")
guided_checks = indexed(OUTPUT / "reference_claims.jsonl", "question_id")
assert len(panel) == 288 and Counter(r["question_id"] for r in panel.values()) == dict.fromkeys(checks, 9)
assert all(guided_checks[q]["claims"] == r["claims"] for q, r in checks.items())
for example_id, row in panel.items():
    for key in ("question_id", "question", "gold_answer", "variant_id", "context_page_ids",
                "context_image_paths", "gold_page_ids", "page_roles", "source_document_keys"):
        assert row[key] == manifest[example_id][key], (example_id, key)

names = ["Frozen base", "Clean SFT", "Distractor SFT", "DPO", "Frozen + guidance"]
colors = ["#29689b", "#d87a23", "#22863d", "#88549f", "#268b89"]
conditions = ["Clean", "Noisy average"]
fields = ["Correctness", "Completeness", "Evidence F1"]
layouts = {
    name: sorted(ex for ex, r in panel.items() if (r["variant_id"] == "clean") == (index == 0))
    for index, name in enumerate(conditions)
}
assert [len(ids) for ids in layouts.values()] == [32, 256]

# Scores printed for the baseline comparison and DPO in the deck's callouts.
# Evidence F1 can be recovered at full precision from the saved response metrics.
original = np.array([
    [[43.75, 43.75, 40.625, 40.625], [39.84375, 37.890625, 40.234375, 41.015625]],
    [[58.8, 61.0, 58.9, 100 * 8124 / 13440], [52.6, 54.8, 55.4, 58.9388]],
    [[0., 0., 0., 0.], [0., 0., 0., 0.]],
])
baseline_filenames = [DOWNLOADS / "response_metrics.jsonl", DOWNLOADS / "response_metrics (1).jsonl",
                      DOWNLOADS / "response_metrics (2).jsonl", DPO / "response_metrics.jsonl"]
for m, filename in enumerate(baseline_filenames):
    raw = indexed(filename)
    assert raw.keys() == panel.keys()
    for c, examples in enumerate(layouts.values()):
        original[2, c, m] = 100 * np.mean([raw[ex]["evidence_f1"] for ex in examples])

# Whisker centers read from slide 7's embedded plot at 1150 px wide.
# Digitization preserves the intervals shown in the deck, including the DPO intervals used there.
upper_px = np.array([
    [[249, 249, 260, 270], [273, 282, 275, 279]],
    [[212, 206, 215, 225], [236, 231, 230, 218]],
    [[134, 123, 128, 126], [164, 192, 143, 154]],
])
lower_px = np.array([
    [[365, 365, 386, 376], [378, 381, 373, 377]],
    [[312, 305, 311, 319], [330, 321, 318, 306]],
    [[179, 123, 168, 155], [206, 220, 164, 169]],
])
axis_zero, axis_hundred = 459.5, 123.0
to_percent = 100 / (axis_zero - axis_hundred)
original_low = (axis_zero - lower_px) * to_percent
original_high = (axis_zero - upper_px) * to_percent

guided_stats = {}
for label, examples in layouts.items():
    groups = {}
    counts = Counter()
    for ex in examples:
        row = metrics[ex]
        assert row["status"] == "ok"
        counts[row["judge_status"]] += 1
        if row["judge_status"] == "not_needed":
            assert ex not in judgments and row["evidence_f1"] == 0
            values = [0, 0, 0]
        else:
            grade = judgments[ex]
            values = [grade["correct"], grade["completeness"], row["evidence_f1"]]
        doc = tuple(panel[ex]["source_document_keys"])
        groups.setdefault(doc, []).append(values)
    assert len(groups) == 32 and len({len(v) for v in groups.values()}) == 1
    scores = 100 * np.array([np.mean(groups[doc], axis=0) for doc in sorted(groups)])
    resampled = np.random.default_rng(42).integers(0, len(scores), (10_000, len(scores)))
    draws = scores[resampled].mean(axis=1)
    guided_stats[label] = {
        "mean": scores.mean(axis=0).tolist(),
        "intervals": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
        "counts": dict(counts),
    }

ink = "#16283a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": ink, "axes.edgecolor": ink, "xtick.color": ink,
                     "ytick.color": ink, "axes.titlecolor": ink, "axes.linewidth": .75})
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), sharey=True)
fig.subplots_adjust(left=.07, right=.986, bottom=.115, top=.76, wspace=.16)
fig.legend(handles=[Patch(facecolor=colors[i], label=name, hatch="///" if i == 4 else None,
                          edgecolor="#164c50" if i == 4 else colors[i]) for i, name in enumerate(names)],
           loc="upper center", bbox_to_anchor=(.5, .985), ncol=5, frameon=False,
           handlelength=1.65, columnspacing=1.5)
error_style = {"ecolor": ink, "elinewidth": .9, "capsize": 3, "capthick": .9}
for index, (ax, title) in enumerate(zip(axes, fields, strict=True)):
    ax.set_title(title, fontsize=16, pad=12)
    ax.set_xticks([0, 1], conditions)
    ax.set_xlim(-.5, 1.5)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#e7ebee", linewidth=.7)
    ax.set_axisbelow(True)
    if index == 0:
        ax.set_ylabel("Score (%)")
    for condition_index, label in enumerate(conditions):
        stats = guided_stats[label]
        values = [*original[index, condition_index], stats["mean"][index]]
        low = [*original_low[index, condition_index], stats["intervals"][index][0]]
        high = [*original_high[index, condition_index], stats["intervals"][index][1]]
        for model_index, (value, lwr, upr) in enumerate(zip(values, low, high, strict=True)):
            x = condition_index + .154 * (model_index - 2)
            guided = model_index == 4
            ax.bar(x, value, width=.14, color=colors[model_index], hatch="///" if guided else None,
                   edgecolor="#164c50" if guided else colors[model_index], linewidth=.6,
                   yerr=[[max(0, value - lwr)], [max(0, upr - value)]], error_kw=error_style)
fig.savefig(OUTPUT / "slide_7_performance_with_document_guidance.png", dpi=300, facecolor="white")
fig.savefig(OUTPUT / "slide_7_performance_with_document_guidance.svg", facecolor="white")
print(json.dumps({"guided": guided_stats, "slide_7_original": original.tolist()}, indent=2))
