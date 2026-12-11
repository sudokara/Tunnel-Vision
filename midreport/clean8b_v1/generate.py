"""Plot a frozen or adapted model on a matched validation or test context panel."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tunnel-vision-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np

from tunnel_vision.common import digest, latest_records, read_jsonl, write_json
from tunnel_vision.summarize import bootstrap_document_ci, summarize

CONDITIONS = ["clean", "random_2_middle", "nearby_2_middle"]
LABELS = ["Clean", "Random +2", "Nearby +2"]
COLORS = ["#28689b", "#d17828", "#a34364"]


def load_panel(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    if meta["config"]["responses"] != 1:
        raise ValueError("These paired plots require one response per context")
    predictions = latest_records(run_dir / "predictions.jsonl")
    judges = latest_records(run_dir / "judgments.jsonl")
    human = latest_records(run_dir / "human_judgments.jsonl")
    for key, judgment in {**judges, **human}.items():
        if key not in predictions or judgment["prediction_hash"] != digest(predictions[key]):
            raise ValueError(f"Stale judgment: {key}")
    # Reuse the metric definitions and human overrides used by the normal CLI.
    with redirect_stdout(io.StringIO()):
        summary = summarize(run_dir)
    rows = read_jsonl(run_dir / "question_metrics.jsonl")
    panel = defaultdict(dict)
    for row in rows:
        row["human_reviewed"] = (row["example_id"], 0) in human
        if row["variant_id"] in panel[row["question_id"]]:
            raise ValueError("Duplicate question/condition")
        panel[row["question_id"]][row["variant_id"]] = row
    if not panel or any(set(variants) != set(next(iter(panel.values()))) or
                        not set(CONDITIONS).issubset(variants) for variants in panel.values()):
        raise ValueError("Requires identical context variants, including clean and both noisy-2-middle conditions")
    panel = sorted(panel.values(), key=lambda v: (v["clean"]["domain"], v["clean"]["question_id"]))
    if any(row["evidence_f1"] is None for variants in panel for row in variants.values()):
        raise ValueError("Finish inference before plotting; evidence metrics are missing")
    return summary, panel


def estimates(panel, field, bootstrap, conditions=CONDITIONS):
    result = []
    for condition in conditions:
        rows = [v[condition] for v in panel]
        result.append({"mean": statistics.mean(r[field] for r in rows) if rows else None,
                       "ci95": bootstrap_document_ci(rows, field, repetitions=bootstrap), "n": len(rows)})
    return result


def bars(ax, values, labels, colors=COLORS):
    for i, value in enumerate(values):
        if value["mean"] is None:
            ax.text(i, .08, "Pending", ha="center")
            continue
        mean, interval = value["mean"], value["ci95"]
        ax.bar(i, mean, width=.58, color=colors[i], zorder=3)
        if interval:
            ax.vlines(i, interval[0], interval[1], color="#253248", lw=1.4, zorder=4)
            ax.hlines(interval, i-.07, i+.07, color="#253248", lw=1.4, zorder=4)
        ax.text(i, 1.06, f"{100 * mean:.1f}%", ha="center", fontsize=11, weight="semibold")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=.45, zorder=0)


def generate(run_dir, out_dir, bootstrap=5000, label="Clean SFT"):
    if bootstrap < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    summary, panel = load_panel(run_dir)
    conditions = list(panel[0])
    if len(conditions) == 3:
        conditions = CONDITIONS
    labels = ["Clean" if c == "clean" else (
        f'{panel[0][c]["distractor_type"].title()} +{panel[0][c]["num_distractors"]}\n'
        f'Gold {dict(beginning="first", middle="middle", end="last")[panel[0][c]["gold_position"]]}')
        for c in conditions] if len(conditions) > 3 else LABELS
    colors = [COLORS[0] if c == "clean" else COLORS[1] if c.startswith("random") else COLORS[2] for c in conditions]
    split = "Test subset" if run_dir.name.startswith("test_") else "Validation pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    semantic = [v for v in panel if all(v[c][m] is not None for c in conditions
                                      for m in ("correctness", "completeness"))]
    stats = {m: estimates(semantic if m in ("correctness", "completeness") else panel, m, bootstrap, conditions)
             for m in ("correctness", "completeness", "evidence_f1", "evidence_precision",
                       "evidence_recall", "distractor_cited")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "axes.axisbelow": True})

    def save(fig, name):
        fig.savefig(out_dir / f"{name}.png", dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = (plt.subplots(3, 1, figsize=(13, 10.5)) if len(conditions) > 3 else
                 plt.subplots(1, 3, figsize=(12, 4.8)))
    for ax, metric, title in zip(axes, ["correctness", "completeness", "evidence_f1"],
                                 ["Fully correct", "Claim completeness", "Evidence F1"]):
        bars(ax, stats[metric], labels, colors)
        n = len(semantic) if metric != "evidence_f1" else len(panel)
        ax.set_title(f"{title}\n{n} matched questions", fontsize=12)
    fig.suptitle(f"{label}: performance by evaluation context", fontsize=16, y=1.01)
    fig.text(.5, -.03, f"{split} · one response per context · original gold pages retained in every context\n"
             "Whiskers: 95% source-document bootstrap intervals; answer scores use the same resolved questions.",
             ha="center", fontsize=10)
    fig.tight_layout()
    save(fig, "performance_by_context")

    fig, axes = plt.subplots(1, 2, figsize=(20 if len(conditions) > 3 else 10.5, 5.5))
    x = np.arange(len(conditions))
    for shift, metric, legend_label, color in [(-.17, "evidence_precision", "Precision", "#28689b"),
                                         (.17, "evidence_recall", "Recall", "#299386")]:
        means = [r["mean"] for r in stats[metric]]
        axes[0].bar(x + shift, means, width=.32, label=legend_label, color=color, zorder=3)
        for position, mean in zip(x + shift, means):
            axes[0].text(position, mean + .025, f"{100 * mean:.0f}%", ha="center", fontsize=10)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.19)
    axes[0].set_yticks([0, .25, .5, .75, 1])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].grid(axis="y", alpha=.45)
    axes[0].set_title("Gold evidence: precision and recall")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.12), ncol=2, frameon=False)
    bars(axes[1], stats["distractor_cited"][1:], labels[1:], colors[1:])
    axes[1].set_title("Responses citing any added page")
    fig.suptitle(f"{label}: evidence selection ({len(panel)} matched questions)", fontsize=16, y=1.01)
    fig.text(.5, -.08, "Page-set overlap with annotated gold pages; this does not establish claim-level faithfulness.\n"
             "Right-panel whiskers: 95% source-document bootstrap intervals. Clean has no added pages.", ha="center", fontsize=10)
    fig.tight_layout()
    save(fig, "evidence_selection")

    values = np.array([[v[c]["completeness"] if v[c]["completeness"] is not None else np.nan
                        for c in conditions] for v in panel])
    fig, ax = plt.subplots(figsize=(max(8.5, len(conditions) * .85 + 6), max(5, len(panel) * .44 + 2)))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#d7dce2")
    heatmap = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=Normalize(0, 1), aspect="auto")
    ax.set_xticks(range(len(conditions)), labels)
    ax.set_yticks(range(len(panel)), [f'{i+1:02d}  {v["clean"]["domain"].replace("_", " ").title()} · '
                                    f'{v["clean"]["question_id"][:8]}' for i, v in enumerate(panel)], fontsize=9)
    for i, variants in enumerate(panel):
        for j, condition in enumerate(conditions):
            row = variants[condition]
            text = "Pending" if row["completeness"] is None else f'{100 * row["completeness"]:.0f}%'
            if row["correctness"] == 0:
                text += " ×"
            if row["human_reviewed"]:
                text += "  H"
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color="white" if row["completeness"] is not None and row["completeness"] > .65 else "#17233b")
    fig.colorbar(heatmap, ax=ax, fraction=.04, pad=.04, format=PercentFormatter(1), label="Required claims covered")
    ax.set_title(f"{label}: completeness for each question", pad=16)
    fig.text(.5, .015, "× = not fully correct · H = human-adjudicated · gray = pending review\n"
             "Completeness measures reference-claim coverage; × can reflect omissions or material errors.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, 1))
    save(fig, "question_completeness")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    all_tokens = [v[c]["reasoning_tokens"] for v in panel for c in conditions if v[c]["reasoning_tokens"] is not None]
    positive = bool(all_tokens) and min(all_tokens) > 0
    low, high = (min(all_tokens) * .75 if positive else 0), max(all_tokens, default=1) * 1.35
    reasoning_pairs = {}
    for ax, condition, context_label, color in zip(axes, CONDITIONS[1:], LABELS[1:], COLORS[1:]):
        pairs = [(v["clean"]["reasoning_tokens"], v[condition]["reasoning_tokens"]) for v in panel
                 if v["clean"]["reasoning_tokens"] is not None and v[condition]["reasoning_tokens"] is not None]
        reasoning_pairs[condition] = len(pairs)
        ax.set_title(f"{context_label}\n{len(pairs)} matched questions")
        if not pairs:
            ax.text(.5, .5, "No parsed reasoning pairs", transform=ax.transAxes, ha="center")
            continue
        clean, noisy = zip(*pairs)
        if positive:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.plot([low, high], [low, high], ls="--", color="#758296", lw=1.2)
        ax.scatter(clean, noisy, s=58, c=color, alpha=.85, edgecolors="white", linewidths=.7, zorder=3)
        ax.set(xlim=(low, high), ylim=(low, high), xlabel="Clean-context reasoning tokens",
               ylabel="Noisy-context reasoning tokens")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.25)
        ax.text(.04, .96, f'Median: {statistics.median(clean):.0f} → {statistics.median(noisy):.0f}\n'
                f'Longer with noise: {sum(b > a for a, b in zip(clean, noisy))}/{len(clean)}',
                transform=ax.transAxes, va="top", fontsize=10)
    fig.suptitle(f"{label}: paired reasoning length", fontsize=16)
    fig.text(.5, .015, "Each point is the same question in two contexts. Above the dashed line = longer with noise.\n"
             + ("Logarithmic axes." if positive else "Linear axes.")
             + " Pairs with missing reasoning boundaries are omitted.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .95))
    save(fig, "paired_reasoning_length")

    inputs = ["run.json", "manifest.jsonl", "predictions.jsonl", "judgments.jsonl", "human_judgments.jsonl"]
    write_json(out_dir / "analysis.json", {"run_dir": str(run_dir.resolve()), "model_label": label, "conditions": conditions,
        "evaluation": split, "context_labels": labels, "bootstrap_repetitions": bootstrap, "bootstrap_seed": 42,
        "input_sha256": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
                         for name in inputs if (run_dir / name).exists()},
        "unique_questions": len(panel), "semantic_matched_questions": len(semantic),
        "semantic_question_ids": [v["clean"]["question_id"] for v in semantic],
        "human_adjudicated_responses": summary["human_adjudicated_responses"],
        "responses_needing_review": summary["responses_needing_review"], "metrics": stats,
        "reasoning_pairs": reasoning_pairs,
        "missing_reasoning_responses": sum(v[c]["reasoning_tokens"] is None for v in panel for c in conditions),
        "questions": [[v[c] for c in conditions] for v in panel]})
    print(f"Wrote four PNGs and analysis.json to {out_dir}; {len(semantic)}/{len(panel)} matched questions scored.")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "downloads/clean8b_v1/clean8b_v1/inference/val_q16_r1_t8192")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--label", default="Clean SFT", help="Model label for plot titles")
    args = parser.parse_args()
    generate(args.run_dir, args.out_dir, args.bootstrap, args.label)


if __name__ == "__main__":
    main()
