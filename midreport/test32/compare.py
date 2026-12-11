"""Compare the three models on the same fully reviewed test panel; no judging."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from midreport.clean8b_v1.generate import estimates, load_panel, plt
from midreport.generate import latex_table, save_figure, tex_escape
from tunnel_vision.common import digest, read_jsonl, write_json
from tunnel_vision.summarize import bootstrap_document_ci

MODELS = {"base8b_v1": "Frozen base", "clean8b_v1": "Clean SFT",
          "distractor8b_v1": "Distractor SFT"}
METRICS = {"correctness": "Correctness", "completeness": "Completeness", "evidence_f1": "Evidence F1"}
DISPLAY_MODELS = {**MODELS, "dpo": "DPO"}
COLORS = ("#28689b", "#d87a25", "#23863d", "#8854a0")
DPO_NOTE = "DPO scores and intervals are supplied aggregates; matching questions and the interval method have not been verified."


def display_stats(stats):
    reported = json.loads((Path(__file__).with_name("dpo_reported.json")).read_text())
    dpo = reported["metrics"]
    assert set(dpo) == {"clean", "noisy"}
    for metrics in dpo.values():
        assert set(metrics) == set(METRICS)
        for result in metrics.values():
            low, high = result["ci95"]
            assert 0 <= low <= result["mean"] <= high <= 1
    return {**stats, "dpo": dpo}


def overall_results(out, stats, n):
    """Render aggregate comparisons without treating supplied DPO scores as paired data."""
    stats = display_stats(stats)
    note = (f"The base and SFT models use the same {n} questions. Their noisy scores average eight contexts within each question, "
            "then average questions. Correctness requires a fully correct answer; evidence F1 measures annotated page-set overlap. " + DPO_NOTE)
    rows = [[label] + [f'{100 * stats[model][context][metric]["mean"]:.1f}'
                       for metric in METRICS for context in ("clean", "noisy")]
            for model, label in DISPLAY_MODELS.items()]
    latex_table(out, "main_results", "Clean and noisy results (percent).", "lrrrrrr",
                ["Model"] + [f"{title} ({context})" for title in METRICS.values() for context in ("clean", "noisy")],
                rows, note, wide=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, metric in zip(axes, METRICS):
        for index, ((model, label), color) in enumerate(zip(DISPLAY_MODELS.items(), COLORS)):
            x = [j + (index - 1.5) * .20 for j in (0, 1)]
            results = [stats[model][c][metric] for c in ("clean", "noisy")]
            ax.bar(x, [r["mean"] * 100 for r in results], width=.18, label=label, color=color)
            for position, result in zip(x, results):
                low, high = result["ci95"]
                ax.vlines(position, 100 * low, 100 * high, color="#263449", lw=1)
                ax.hlines([100 * low, 100 * high], position-.025, position+.025, color="#263449", lw=1)
                ax.text(position, result["mean"] * 100 + 2, f'{100 * result["mean"]:.1f}', ha="center", fontsize=8)
        ax.set(title=METRICS[metric], xticks=[0, 1], xticklabels=["Clean", "Noisy average"], ylim=(0, 112))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Clean and noisy performance: base, SFT and DPO")
    fig.text(.5, .10, f"Base/SFT: {n} matched questions; 95% source-document bootstrap intervals. DPO: supplied scores and intervals.\n"
             "DPO question matching and interval method not verified; no paired DPO significance claims.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .17, 1, .94))
    save_figure(out, "model_comparison", fig)


def context_mean(variants, metric, context):
    if context == "clean":
        return variants["clean"][metric]
    return statistics.mean(row[metric] for condition, row in variants.items() if condition != "clean")


def estimate(panel, metric, context, repetitions, reference=None):
    rows = []
    for qid, variants in panel.items():
        value = context_mean(variants, metric, context)
        if reference is not None:
            value -= context_mean(reference[qid], metric, context)
        rows.append({**variants["clean"], "value": value})
    return {"mean": statistics.mean(r["value"] for r in rows),
            "ci95": bootstrap_document_ci(rows, "value", repetitions=repetitions), "n": len(rows)}


def performance_by_context(panels, out, repetitions):
    conditions = list(next(iter(panels["base8b_v1"].values())))
    labels = []
    for condition in conditions:
        if condition == "clean":
            labels.append("Clean")
        else:
            kind, count, position = condition.split("_")
            position = {"beginning": "first", "middle": "middle", "end": "last"}[position]
            labels.append(f"{kind.title()} +{count}\nGold {position}")
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for index, (model, label) in enumerate(MODELS.items()):
            results = estimates(list(panels[model].values()), metric, repetitions, conditions)
            positions = [i + (index - 1) * .25 for i in range(len(conditions))]
            ax.bar(positions, [100 * r["mean"] for r in results], width=.23, label=label, zorder=3)
            for position, result in zip(positions, results):
                high = result["mean"]
                if result["ci95"]:
                    low, high = result["ci95"]
                    ax.vlines(position, 100 * low, 100 * high, color="#263449", lw=1, zorder=4)
                    ax.hlines([100 * low, 100 * high], position - .035, position + .035,
                              color="#263449", lw=1, zorder=4)
                ax.text(position, 100 * high + 2, f'{100 * result["mean"]:.1f}', ha="center", fontsize=8)
        ax.set(title=title, ylabel="Score (%)", ylim=(0, 113), xticks=range(len(conditions)))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=.2, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticklabels(labels, fontsize=10)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .965), ncol=3, frameon=False)
    n = len(panels["base8b_v1"])
    fig.suptitle(f"Performance by evaluation context: {n} matched test questions", y=.99, fontsize=16)
    fig.text(.5, .015, "One response per question/context. Whiskers: 95% source-document bootstrap intervals.\n"
             "Gold first/middle/last describes the position of the gold-evidence block among supplied pages.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .94))
    save_figure(out, "performance_by_context", fig)


def load_models():
    panels, provenance = {}, {}
    for model in MODELS:
        run = ROOT / "downloads/test32" / model / "test_q32_r1_t8192"
        summary, panel = load_panel(run)
        if summary["responses_needing_review"] or any(row[m] is None for v in panel for row in v.values() for m in METRICS):
            raise ValueError(f"Finish human review before comparing: {model}")
        panels[model] = {v["clean"]["question_id"]: v for v in panel}
        provenance[model] = {"manifest_hash": digest(read_jsonl(run / "manifest.jsonl")),
                             "human_labels_hash": digest(read_jsonl(run / "human_judgments.jsonl")),
                             "human_adjudicated_responses": summary["human_adjudicated_responses"]}
    if len({p["manifest_hash"] for p in provenance.values()}) != 1:
        raise ValueError("Models must use the identical question/context manifest")
    return panels, provenance


def generate(out, repetitions=5000):
    out = Path(out)
    panels, provenance = load_models()
    conditions = list(next(iter(panels["base8b_v1"].values())))
    stats = {model: {context: {metric: estimate(panel, metric, context, repetitions) for metric in METRICS}
                     for context in ("clean", "noisy")} for model, panel in panels.items()}
    paired = {f"{model}_minus_{baseline}": {
        context: {metric: estimate(panels[model], metric, context, repetitions, panels[baseline]) for metric in METRICS}
        for context in ("clean", "noisy")}
        for model, baseline in (("clean8b_v1", "base8b_v1"), ("distractor8b_v1", "clean8b_v1"))}
    n = len(panels["base8b_v1"])
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Same {n} questions for all models. Noisy scores average the eight tested noisy contexts within each question, "
            "then average questions; this is the tested grid, not a balanced full factorial. "
            "Correctness requires a fully correct answer. Evidence F1 measures annotated page-set overlap.")
    overall_results(out, stats, n)
    rows = []
    for condition in conditions:
        rows.append([tex_escape(condition.replace("_", " "))] + [
            f'{100 * statistics.mean(v[condition][metric] for v in panels[model].values()):.1f}'
            for metric in ("correctness", "evidence_f1") for model in MODELS])
    latex_table(out, "condition_results", "Test results by context (percent).", "lrrrrrr",
                ["Context", "Base correct", "Clean SFT correct", "Distractor SFT correct",
                 "Base F1", "Clean SFT F1", "Distractor SFT F1"], rows, note, wide=True)
    rows = []
    for key, contexts in paired.items():
        model, baseline = key.split("_minus_")
        for context, metrics in contexts.items():
            cells = []
            for result in metrics.values():
                low, high = result["ci95"]
                cells.append(f'{100 * result["mean"]:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]')
            rows.append([MODELS[model] + " minus " + MODELS[baseline], context.title(), *cells])
    latex_table(out, "paired_differences", "Paired model differences (percentage points; 95 percent intervals).",
                "llrrr", ["Comparison", "Context", *METRICS.values()], rows,
                note + f" Intervals use {repetitions} paired source-document bootstrap resamples, seed 42. "
                "Intervals crossing zero do not establish a directional gain on this sample.", wide=True)
    performance_by_context(panels, out, repetitions)
    write_json(out / "comparison.json", {"unique_questions": n, "conditions": conditions, "provenance": provenance,
               "bootstrap_repetitions": repetitions, "bootstrap_seed": 42, "metrics": stats, "paired_differences": paired})
    lines = [f"Matched test insights: {n} questions x {len(conditions)} contexts x three models",
             "All human reviews applied; no unresolved scores. Percentages below use all matched questions.", "",
             "Model                 Clean correct  Noisy correct  Clean F1  Noisy F1"]
    for model, label in MODELS.items():
        values = [100 * stats[model][context][metric]["mean"]
                  for metric in ("correctness", "evidence_f1") for context in ("clean", "noisy")]
        lines.append(f'{label:22s}' + "  ".join(f"{v:10.2f}" for v in values))
    lines += ["", "Distractor SFT minus clean SFT (paired differences):"]
    for context, metrics in paired["distractor8b_v1_minus_clean8b_v1"].items():
        for metric, result in metrics.items():
            low, high = result["ci95"]
            lines.append(f'{context.title()} {METRICS[metric]}: {100 * result["mean"]:+.2f} percentage points '
                         f'(95% interval {100 * low:+.2f} to {100 * high:+.2f}).')
    lines += ["", "Interpretation:",
              "The clearest observed benefit of distractor training is evidence-page selection in noisy contexts. "
              "It substantially reduces the evidence-F1 loss of clean-only SFT.",
              "Answer correctness and completeness show much smaller noisy-context gains. Their paired intervals include "
              "zero in this evaluation, so these results do not establish an answer-quality improvement.",
              "Clean-context correctness differs by just one question between the SFT models. This small panel does not "
              "establish a clean-answer degradation; the corresponding interval also includes zero.",
              "The frozen base remains competitive on answer correctness. Clean-only SFT improves claim completeness "
              "descriptively, but does not establish an answer-correctness gain over the base on this panel.",
              "These are aggregate observations from one response per question/context, not causal explanations of training behavior.",
              "", "How to read these results:", note,
              f"Uncertainty uses {repetitions} source-document bootstrap resamples, seed 42. Model differences are paired "
              "within question before resampling; the 288 contexts per model are not 288 independent questions.",
              "Evidence F1 measures agreement with annotated gold page sets, not whether every generated claim is visually supported.",
              "Valid generations without a final answer remain zero-scored. Missing reasoning boundaries are excluded only from "
              "the reasoning-pair plots. Shorter parsed reasoning is not proof of better reasoning.",
              "Earlier comparisons excluded one question pending human review. This report includes it; use these full-panel "
              "values instead of the earlier 31-question values."]
    (out / "insights.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote two comparison PNGs, three LaTeX tables, comparison.json, and insights.txt to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    generate(Path(__file__).resolve().parent, args.bootstrap)
