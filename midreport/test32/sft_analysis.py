"""Paired tests of distractor-SFT benefits and drawbacks, using saved judgments."""
import argparse
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from midreport.test32.compare import METRICS, MODELS, load_models, plt, save_figure
from tunnel_vision.common import write_json
from tunnel_vision.summarize import bootstrap_document_ci

SFT = ("clean8b_v1", "distractor8b_v1")
COLORS = ("#e1812c", "#299641")


def means(panel, metric, conditions):
    return {qid: statistics.mean(variants[c][metric] for c in conditions) for qid, variants in panel.items()}


def score(panel, values, repetitions):
    rows = [{**panel[qid]["clean"], "value": value} for qid, value in values.items()]
    return {"mean": statistics.mean(values.values()),
            "ci95": bootstrap_document_ci(rows, "value", repetitions), "questions": len(rows)}


def paired_effects(clean, distractor, metric, noisy, repetitions):
    c0, cn = means(clean, metric, ["clean"]), means(clean, metric, noisy)
    d0, dn = means(distractor, metric, ["clean"]), means(distractor, metric, noisy)
    effects = {"Clean performance": {q: d0[q] - c0[q] for q in clean},
               "Noisy performance": {q: dn[q] - cn[q] for q in clean},
               "Noise-gap reduction": {q: (c0[q] - cn[q]) - (d0[q] - dn[q]) for q in clean}}
    return {name: score(clean, values, repetitions) for name, values in effects.items()}


def errorbars(ax, x, results, color):
    for position, result in zip(x, results):
        if result["ci95"]:
            low, high = result["ci95"]
            ax.vlines(position, 100 * low, 100 * high, color=color, lw=1.2)
            ax.hlines([100 * low, 100 * high], position - .035, position + .035, color=color, lw=1.2)


def finish(fig, out, name, title, note, legend=False):
    fig.suptitle(title, fontsize=16, y=.995)
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .96), ncol=2, frameon=False)
    fig.text(.5, .015, note, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .91 if legend else .94))
    save_figure(out, name, fig)


def transitions(panel, noisy):
    return [[statistics.mean(statistics.mean(float(v["clean"]["correctness"] == a and
                v[c]["correctness"] == b) for c in noisy) for v in panel.values()) for b in (0, 1)] for a in (0, 1)]


def generate(panels, provenance, out, repetitions=5000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clean, distractor = (panels[m] for m in SFT)
    conditions = list(next(iter(clean.values())))
    noisy = [c for c in conditions if c != "clean"]
    n = len(clean)
    stats = {"questions": n, "noisy_conditions": noisy, "provenance": provenance,
             "bootstrap_repetitions": repetitions, "bootstrap_seed": 42}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True})

    stats["effects"] = {m: paired_effects(clean, distractor, m, noisy, repetitions) for m in METRICS}
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for i, (name, result) in enumerate(stats["effects"][metric].items()):
            mean = 100 * result["mean"]
            if result["ci95"]:
                ax.hlines(i, *[100 * v for v in result["ci95"]], color="#3c5269", lw=2)
            ax.scatter(mean, i, color="#299641" if mean >= 0 else "#b44252", s=65, zorder=3)
            ax.annotate(f"{mean:+.1f}", (mean, i), xytext=(0, 10), textcoords="offset points", ha="center")
        ax.axvline(0, color="#687689", ls="--", lw=1)
        ax.set(yticks=range(3), yticklabels=list(stats["effects"][metric]), ylim=(-.6, 2.6),
               title=title, xlabel="Difference (percentage points)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    finish(fig, out, "sft_effects", "Does distractor training help, and what does it cost?",
           f"{n} matched questions; 95% paired source-document bootstrap intervals. Positive = advantage for distractor SFT.\n"
           "Noise-gap reduction = noisy-performance gain minus clean-performance gain; read alongside both absolute gains.")

    random = [f"random_2_{p}" for p in ("beginning", "middle", "end")]
    nearby = [f"nearby_2_{p}" for p in ("beginning", "middle", "end")]
    ablations = [("Number of random pages\nGold first", ["0", "1", "2", "4"],
                  [["clean"], ["random_1_beginning"], ["random_2_beginning"], ["random_4_beginning"]]),
                 ("Distractor type: two pages\nAverage of all three positions", ["Random", "Nearby"], [random, nearby]),
                 ("Gold position\nTwo random pages", ["First", "Middle", "Last"], [[c] for c in random]),
                 ("Gold position\nTwo nearby pages", ["First", "Middle", "Last"], [[c] for c in nearby])]
    stats["ablations"] = {}
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for column, (title, labels, groups) in enumerate(ablations):
        stats["ablations"][title] = {}
        for row, metric in enumerate(METRICS):
            ax = axes[row, column]
            stats["ablations"][title][metric] = {}
            for model, color in zip(SFT, COLORS):
                results = [score(panels[model], means(panels[model], metric, group), repetitions) for group in groups]
                stats["ablations"][title][metric][model] = results
                locations = [0, 1, 2, 4] if column == 0 else list(range(len(groups)))
                x = [i + (-.035 if model == SFT[0] else .035) for i in locations]
                ax.plot(x, [100 * r["mean"] for r in results], marker="o", color=color, label=MODELS[model])
                errorbars(ax, x, results, color)
            ax.set(xticks=locations, xticklabels=labels, ylim=(0, 106), yticks=[0, 25, 50, 75, 100])
            ax.grid(axis="y", alpha=.2)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(METRICS[metric] + " (%)")
    finish(fig, out, "sft_robustness_ablations", "Where does distractor-aware SFT help? Controlled comparisons",
           "95% source-document bootstrap intervals; the same questions are used at every point.\n"
           "Count varies only random pages with gold first. Type compares two pages with balanced positions.", True)

    citation_metrics = {"evidence_precision": "Precision", "evidence_recall": "Recall",
                        "evidence_exact": "Exact page set", "distractor_cited": "Any added page cited"}
    stats["citations"] = {}
    stats["citation_effects"] = {}
    for metric in citation_metrics:
        c, d = means(clean, metric, noisy), means(distractor, metric, noisy)
        stats["citation_effects"][metric] = score(clean, {q: d[q] - c[q] for q in clean}, repetitions)
    stats["answer_citation_outcomes"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    categories = ["Correct, added cited", "Correct, no added cited", "Wrong, gold cited", "Wrong, no gold cited"]
    for index, (model, color) in enumerate(zip(SFT, COLORS)):
        results = [score(panels[model], means(panels[model], metric, noisy), repetitions) for metric in citation_metrics]
        stats["citations"][model] = dict(zip(citation_metrics, results))
        x = [i + (index - .5) * .32 for i in range(4)]
        axes[0].bar(x, [100 * r["mean"] for r in results], width=.3, color=color, label=MODELS[model])
        errorbars(axes[0], x, results, "#263449")
        shares = []
        for category in range(4):
            values = {}
            for qid, variants in panels[model].items():
                outcomes = []
                for condition in noisy:
                    r = variants[condition]
                    outcome = (0 if r["distractor_cited"] else 1) if r["correctness"] else (2 if r["evidence_recall"] > 0 else 3)
                    outcomes.append(float(outcome == category))
                values[qid] = statistics.mean(outcomes)
            shares.append(statistics.mean(values.values()))
        stats["answer_citation_outcomes"][model] = dict(zip(categories, shares))
        left = 0
        for label, share, shade in zip(categories, shares, ("#78b8a1", "#28756a", "#dc9a60", "#a54651")):
            axes[1].barh(index, 100 * share, left=left, color=shade, label=label if index == 0 else None)
            if share > .075:
                axes[1].text(left + 50 * share, index, f"{100 * share:.1f}%", ha="center", va="center", color="white", fontsize=9)
            left += 100 * share
    axes[0].set(xticks=range(4), xticklabels=["Precision", "Recall", "Exact set", "Any added\npage cited"],
                ylim=(0, 110), ylabel="Responses / score (%)", title="Citation behavior on noisy inputs")
    axes[0].grid(axis="y", alpha=.2)
    axes[1].set(yticks=[0, 1], yticklabels=[MODELS[m] for m in SFT], xlim=(0, 100),
                xlabel="Share of noisy responses (%)", title="Correctness and citations are different outcomes")
    axes[1].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, fontsize=9, frameon=False)
    finish(fig, out, "sft_evidence_behavior", "Better evidence selection does not necessarily mean better answers",
           "Left whiskers: 95% document-bootstrap intervals. Lower added-page citation rate is better; higher precision/recall/exact is better.\n"
           "Right categories partition responses: wrong answers can also cite added pages. Citations do not establish causal reliance or faithfulness.", True)

    stats["answer_transitions"] = {m: transitions(panels[m], noisy) for m in SFT}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.8))
    matrices = [stats["answer_transitions"][m] for m in SFT]
    matrices.append([[statistics.mean(statistics.mean(float(clean[q][c]["correctness"] == a and
                     distractor[q][c]["correctness"] == b) for c in noisy) for q in clean) for b in (0, 1)] for a in (0, 1)])
    stats["paired_noisy_correctness"] = matrices[-1]
    for ax, matrix, title in zip(axes, matrices, ("Clean SFT: adding noise", "Distractor SFT: adding noise", "Same noisy input: changing model")):
        ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
        for a in (0, 1):
            for b in (0, 1):
                ax.text(b, a, f"{100 * matrix[a][b]:.1f}%", ha="center", va="center",
                        color="white" if matrix[a][b] > .5 else "#17233b", fontsize=16)
        ax.set(xticks=[0, 1], xticklabels=["Wrong", "Correct"], yticks=[0, 1], yticklabels=["Wrong", "Correct"], title=title)
        ax.set_xlabel("Distractor SFT" if ax is axes[2] else "Noisy context")
        ax.set_ylabel("Clean SFT" if ax is axes[2] else "Clean context")
    common = [q for q in clean if clean[q]["clean"]["correctness"] == distractor[q]["clean"]["correctness"] == 1]
    stats["shared_clean_correct_retention"] = {}
    ax = axes[3]
    for i, (model, color) in enumerate(zip(SFT, COLORS)):
        values = {q: means(panels[model], "correctness", noisy)[q] for q in common}
        if values:
            result = score(panels[model], values, repetitions)
            stats["shared_clean_correct_retention"][model] = result
            ax.bar(i, 100 * result["mean"], color=color, width=.6)
            errorbars(ax, [i], [result], "#263449")
            ax.text(i, 50, f'{100 * result["mean"]:.1f}%', ha="center", color="white")
    ax.set(xticks=[0, 1], xticklabels=["Clean SFT", "Distractor SFT"], ylim=(0, 105),
           title=f"Both solve cleanly: {len(common)} questions", ylabel="Still correct with noise (%)")
    finish(fig, out, "sft_answer_transitions", "Does noise change a correct answer, and which responses does training fix?",
           "Matrices total 100%; cells are joint proportions. Third panel compares models on the same noisy inputs.\n"
           "Last panel uses only questions both models answer correctly when clean; whiskers are 95% document-bootstrap intervals.")

    stats["output_cost"] = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))
    eligible = {}
    for context, group in (("Clean", ["clean"]), ("Noisy", noisy)):
        eligible[context] = {q: [c for c in group if all(panels[m][q][c]["reasoning_tokens"] is not None for m in SFT)] for q in clean}
    for ax, (metric, title, scale) in zip(axes, (("reasoning_tokens", "Parsed reasoning tokens", 1),
                       ("total_output_tokens", "All generated tokens", 1), ("truncated", "Output budget exhausted (%)", 100))):
        stats["output_cost"][metric] = {}
        for index, (model, color) in enumerate(zip(SFT, COLORS)):
            results = []
            for context, group in (("Clean", ["clean"]), ("Noisy", noisy)):
                valid = eligible[context] if metric == "reasoning_tokens" else {q: group for q in clean}
                values = {q: statistics.mean(panels[model][q][c][metric] for c in cs) for q, cs in valid.items() if cs}
                result = score(panels[model], values, repetitions)
                result["question_context_pairs"] = sum(len(cs) for cs in valid.values())
                results.append(result)
            stats["output_cost"][metric][model] = dict(zip(("Clean", "Noisy"), results))
            x = [i + (index - .5) * .3 for i in range(2)]
            ax.bar(x, [scale * r["mean"] for r in results], width=.28, color=color, label=MODELS[model])
            for position, result in zip(x, results):
                if result["ci95"]:
                    ax.vlines(position, *[scale * v for v in result["ci95"]], color="#263449", lw=1)
            ax.set(xticks=[0, 1], xticklabels=["Clean", "Noisy average"], title=title)
            ax.grid(axis="y", alpha=.2)
    parsed_n = [sum(len(cs) for cs in eligible[c].values()) for c in ("Clean", "Noisy")]
    finish(fig, out, "sft_output_cost", "Output-length tradeoffs at the same generation budget",
           f"95% document-bootstrap intervals. Reasoning uses shared parsed pairs only: {parsed_n[0]} clean, {parsed_n[1]} noisy.\n"
           "All-output and exhaustion panels include every response, including failures. Descriptive comparison; not a reasoning-budget intervention.", True)
    write_json(out / "analysis.json", stats)
    print(f"Wrote five SFT comparison PNGs and analysis.json to {out}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    panels, provenance = load_models()
    generate(panels, provenance, Path(__file__).resolve().parent / "sft_comparison", args.bootstrap)
