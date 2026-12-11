"""Analyze saved page-order interventions locally; never load models or call a judge."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from midreport.test32.compare import MODELS, load_models, plt, save_figure, latex_table
from midreport.test32.sft_analysis import score, errorbars
from tunnel_vision.common import digest, latest_records, read_jsonl, write_json, write_jsonl

POSITIONS = ("beginning", "middle", "end")
KINDS = ("random", "nearby")
METRICS = {"correctness": "Correctness", "completeness": "Completeness",
           "evidence_f1": "Evidence F1", "distractor_cited": "Any added page cited"}
COLORS = ("#28689b", "#e1812c", "#299641")


def order_cases(manifest, predictions):
    indexed = {(r["question_id"], r["variant_id"]): r for r in manifest}
    if len(indexed) != len(manifest):
        raise ValueError("Duplicate question/context in manifest")
    cases = {}
    for qid in sorted({r["question_id"] for r in manifest}):
        for kind in KINDS:
            rows = [indexed[(qid, f"{kind}_2_{p}")] for p in POSITIONS]
            gold = rows[0]["gold_page_ids"]
            added = [p for p in rows[0]["context_page_ids"] if p not in gold]
            expected = [gold + added, added[:1] + gold + added[1:], added + gold]
            image_map = dict(zip(rows[0]["context_page_ids"], rows[0]["context_image_paths"]))
            controls = set()
            for row, order in zip(rows, expected):
                if len(added) != 2 or row["context_page_ids"] != order or row["gold_page_ids"] != gold:
                    raise ValueError(f"Page set/order is not a matched intervention: {qid}/{kind}")
                if dict(zip(row["context_page_ids"], row["context_image_paths"])) != image_map:
                    raise ValueError(f"Images differ across positions: {qid}/{kind}")
                if any(row[k] != rows[0][k] for k in ("question", "gold_answer", "dataset_revision", "source_document_keys")):
                    raise ValueError(f"Question/reference differs across positions: {qid}/{kind}")
                pred = predictions[(row["example_id"], 0)]
                if pred["status"] != "ok":
                    raise ValueError(f"Missing successful generation: {row['example_id']}")
                controls.add((pred["seed"], pred["input_tokens"], pred["visual_tokens"]))
            if len(controls) != 1:
                raise ValueError(f"Sampling seeds or input lengths differ across positions: {qid}/{kind}")
            cases[(qid, kind)] = {"rows": rows, "gold": gold, "added": added}
    return cases


def contrasts(rows, metric):
    first, middle, last = [r[metric] for r in rows]
    return {"middle_minus_edges": middle - (first + last) / 2, "last_minus_first": last - first}


def generate(out, repetitions=5000):
    panels, provenance = load_models()
    saved, configurations = {}, []
    for model in MODELS:
        run = ROOT / "downloads/test32" / model / "test_q32_r1_t8192"
        predictions = latest_records(run / "predictions.jsonl")
        saved[model] = {"predictions": predictions, "cases": order_cases(read_jsonl(run / "manifest.jsonl"), predictions)}
        provenance[model]["predictions_hash"] = digest(read_jsonl(run / "predictions.jsonl"))
        provenance[model]["judgments_hash"] = digest(read_jsonl(run / "judgments.jsonl"))
        config = json.loads((run / "run.json").read_text())["config"]
        configurations.append({k: v for k, v in config.items() if k not in ("adapter", "adapter_hash")})
    if any(c != configurations[0] for c in configurations[1:]):
        raise ValueError("Models must share inference settings, apart from adapters")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(panels["base8b_v1"])
    stats = {"questions": n, "positions": POSITIONS, "bootstrap_repetitions": repetitions,
             "bootstrap_seed": 42, "matched_page_order_verified": True, "provenance": provenance,
             "models": {}, "identical_answer_score_disagreements": []}
    changed = []
    for model, panel in panels.items():
        stats["models"][model] = {}
        for kind in KINDS:
            groups = {q: [v[f"{kind}_2_{p}"] for p in POSITIONS] for q, v in panel.items()}
            records = {"means": {metric: [statistics.mean(rows[i][metric] for rows in groups.values()) for i in range(3)]
                                  for metric in METRICS}, "contrasts": {}}
            for contrast in ("middle_minus_edges", "last_minus_first"):
                records["contrasts"][contrast] = {metric: score(panel,
                    {q: contrasts(rows, metric)[contrast] for q, rows in groups.items()}, repetitions) for metric in METRICS}
            correctness_changed, citation_changed, outcomes = {}, {}, [0, 0, 0]
            citation_rates = [[0.0] * 3 for _ in POSITIONS]
            for qid, rows in groups.items():
                case = saved[model]["cases"][(qid, kind)]
                preds = [saved[model]["predictions"][(r["example_id"], 0)] for r in case["rows"]]
                cited = [set(p["predicted_page_ids"]) for p in preds]
                correctness_changed[qid] = float(len({r["correctness"] for r in rows}) > 1)
                citation_changed[qid] = float(any(s != cited[0] for s in cited[1:]))
                outcomes[2 if correctness_changed[qid] else 0 if rows[0]["correctness"] else 1] += 1
                for i, ids in enumerate(cited):
                    for j, pages in enumerate((case["gold"], case["added"][:1], case["added"][1:])):
                        citation_rates[i][j] += float(bool(ids.intersection(pages))) / n
                for a, b in combinations(range(3), 2):
                    answer = preds[a].get("final_answer")
                    if answer and " ".join(answer.split()) == " ".join((preds[b].get("final_answer") or "").split()):
                        if any(rows[a][m] != rows[b][m] for m in ("correctness", "completeness")):
                            stats["identical_answer_score_disagreements"].append(
                                {"model": model, "question_id": qid, "kind": kind, "positions": [POSITIONS[a], POSITIONS[b]]})
                if correctness_changed[qid] or citation_changed[qid]:
                    changed.append({"model": model, "kind": kind, "question_id": qid,
                        "question": case["rows"][0]["question"], "reference_answer": case["rows"][0]["gold_answer"],
                        "correctness_changed": bool(correctness_changed[qid]), "citation_set_changed": bool(citation_changed[qid]),
                        "by_position": {p: {"final_answer": pred.get("final_answer"), "cited_page_ids": pred["predicted_page_ids"],
                            "context_page_ids": manifest["context_page_ids"], "context_image_paths": manifest["context_image_paths"],
                            **{m: row[m] for m in METRICS}} for p, manifest, pred, row in zip(POSITIONS, case["rows"], preds, rows)}})
            records.update(correctness_changed=score(panel, correctness_changed, repetitions),
                           citation_set_changed=score(panel, citation_changed, repetitions),
                           correctness_pattern_counts=dict(zip(("always_correct", "always_wrong", "changes"), outcomes)),
                           citation_rates=citation_rates)
            stats["models"][model][kind] = records
    stats["sft_middle_effect_difference"] = {kind: {metric: score(panels["clean8b_v1"],
        {q: contrasts([panels["distractor8b_v1"][q][f"{kind}_2_{p}"] for p in POSITIONS], metric)["middle_minus_edges"] -
             contrasts([panels["clean8b_v1"][q][f"{kind}_2_{p}"] for p in POSITIONS], metric)["middle_minus_edges"]
         for q in panels["clean8b_v1"]}, repetitions) for metric in METRICS} for kind in KINDS}

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
    for ax, metric in zip(axes, ("correctness", "completeness", "evidence_f1")):
        labels = []
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            for j, kind in enumerate(KINDS):
                y = 2*i + j
                result = stats["models"][model][kind]["contrasts"]["middle_minus_edges"][metric]
                if result["ci95"]:
                    ax.hlines(y, *[100*v for v in result["ci95"]], color=color, lw=2)
                ax.scatter(100*result["mean"], y, color=color, marker="o" if j == 0 else "s", zorder=3)
                ax.annotate(f'{100*result["mean"]:+.1f}', (100*result["mean"], y), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=9)
                labels.append(MODELS[model] + " / " + kind)
        ax.axvline(0, color="#687689", ls="--", lw=1)
        ax.set(title=METRICS[metric], yticks=range(6), yticklabels=labels if ax is axes[0] else [],
               xlabel="Middle minus mean(first, last), pp", ylim=(5.6, -.6))
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Does putting gold evidence in the middle hurt?", fontsize=16)
    fig.text(.5, .02, f"Same {n} questions and identical page sets; two added pages. Negative = worse performance in the middle.\n"
             "Whiskers: 95% paired source-document bootstrap intervals. Circles: random; squares: nearby.", ha="center")
    fig.tight_layout(rect=(0, .1, 1, .94))
    save_figure(out, "paired_position_effects", fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for i, kind in enumerate(KINDS):
        for j, (model, color) in enumerate(zip(MODELS, COLORS)):
            record = stats["models"][model][kind]
            left = 0
            for category, shade in zip(("always_correct", "always_wrong", "changes"), ("#28756a", "#b65b65", "#e2ab4f")):
                value = 100*record["correctness_pattern_counts"][category]/n
                axes[i, 0].barh(j, value, left=left, color=shade, label=category.replace("_", " ") if j == 0 else None)
                if value > 5:
                    axes[i, 0].text(left + value/2, j, f"{value:.1f}%", ha="center", va="center", color="white")
                left += value
            result = record["citation_set_changed"]
            axes[i, 1].bar(j, 100*result["mean"], color=color, width=.6)
            errorbars(axes[i, 1], [j], [result], "#263449")
            axes[i, 1].text(j, 100*result["mean"]+2, f'{round(n*result["mean"])}/{n}', ha="center")
        axes[i, 0].set(yticks=range(3), yticklabels=list(MODELS.values()), xlim=(0, 100), title=kind.title()+": correctness across all three orders")
        axes[i, 0].invert_yaxis()
        axes[i, 1].set(xticks=range(3), xticklabels=list(MODELS.values()), ylim=(0, 110),
                       title=kind.title()+": cited page set changes", ylabel="Questions (%)")
        axes[i, 1].grid(axis="y", alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .96), ncol=3, frameon=False)
    fig.suptitle("Aggregate scores can hide sensitivity to page order", fontsize=16)
    fig.text(.5, .015, "Correctness stability is not semantic equivalence of answers. Always wrong is not successful robustness.\n"
             "Citation change compares exact page-ID sets, ignoring the order in which citations were emitted; whiskers are 95% document-bootstrap intervals.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .92))
    save_figure(out, "order_sensitivity", fig)

    fig, axes = plt.subplots(3, 2, figsize=(10, 10))
    for i, model in enumerate(MODELS):
        for j, kind in enumerate(KINDS):
            ax = axes[i, j]
            matrix = stats["models"][model][kind]["citation_rates"]
            ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f"{100*matrix[a][b]:.1f}%", ha="center", va="center", color="white" if matrix[a][b] > .65 else "#17233b")
            ax.set(xticks=range(3), xticklabels=["Gold (any)", "Distractor 1", "Distractor 2"],
                   yticks=range(3), yticklabels=["Gold first", "Gold middle", "Gold last"], title=MODELS[model]+" / "+kind)
    fig.suptitle("Which page identities are cited when their positions change?", fontsize=15)
    fig.text(.5, .015, "Each cell is the fraction of questions citing that page/group. Distractor identities and their relative order stay fixed.\n"
             "Gold (any) means at least one annotated gold page; the gold block can contain multiple pages. These are citations, not attention weights.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    save_figure(out, "page_citations_by_order", fig)

    for contrast, caption in (("middle_minus_edges", "Middle minus average edge performance"), ("last_minus_first", "Last minus first performance")):
        rows = []
        for model in MODELS:
            for kind in KINDS:
                results = stats["models"][model][kind]["contrasts"][contrast]
                rows.append([MODELS[model], kind.title()] + [f'{100*r["mean"]:+.1f} [{100*r["ci95"][0]:+.1f}, {100*r["ci95"][1]:+.1f}]' for r in results.values()])
        latex_table(out, contrast, caption+" (percentage points; 95 percent paired intervals).", "llrrrr",
                    ["Model", "Pages", "Correctness", "Completeness", "Evidence F1", "Added-page citations"], rows,
                    f"Same {n} questions, gold pages and two distractors at all three positions. Positive answer/F1 differences mean higher scores; "
                    "positive added-page citation differences mean more distractor citations. Intervals resample source documents.", wide=True)
    changed.sort(key=lambda r: (not r["correctness_changed"], r["model"], r["kind"], r["question_id"]))
    write_jsonl(out / "changed_questions.jsonl", changed)
    write_json(out / "analysis.json", stats)
    lines = ["Page-order analysis of existing test runs", "",
             f"{n} questions x two distractor types x three gold positions x three models = {n*18} saved responses.",
             "No new generation, judging, model loading or Modal invocation.",
             "Verified matching page IDs/image paths, unchanged question/reference, fixed distractor order, "
             "and matched sampling seeds across positions. All models share inference settings apart from adapters.", "",
             "Nearby distractors: where is the evidence-selection weakness?", "Model: F1 first / middle / last; added-page citations first / middle / last"]
    for model in MODELS:
        record = stats["models"][model]["nearby"]
        means = record["means"]
        lines.append(MODELS[model] + ": " + " / ".join(f"{100*v:.2f}%" for v in means["evidence_f1"]) + "; " +
                     " / ".join(f"{100*v:.2f}%" for v in means["distractor_cited"]))
    for metric in ("evidence_f1", "distractor_cited"):
        result = stats["models"]["distractor8b_v1"]["nearby"]["contrasts"]["middle_minus_edges"][metric]
        lines.append(f'Distractor SFT, nearby {METRICS[metric]}: middle minus edges {100*result["mean"]:+.2f} pp '
                     f'(95% interval {100*result["ci95"][0]:+.2f} to {100*result["ci95"][1]:+.2f}).')
    lines += ["", "Stability across all three orders:"]
    for model in MODELS:
        for kind in KINDS:
            record = stats["models"][model][kind]
            lines.append(f'{MODELS[model]}, {kind}: correctness changes for {record["correctness_pattern_counts"]["changes"]}/{n} questions; '
                         f'citation sets change for {round(n*record["citation_set_changed"]["mean"])}/{n}.')
    lines += ["", "Interpretation:",
              "Distractor SFT has a clear nearby-middle citation weakness: it cites more added pages while still citing gold pages. "
              "Its absolute evidence F1 nevertheless remains above clean SFT in each nearby position.",
              "For random pages, distractor SFT makes no added-page citations in these three contexts. "
              "Its citation sets are more stable than clean SFT, although its answer correctness still changes with order.",
              "Clean SFT has identical aggregate random-context correctness at all three positions, but individual questions switch "
              "between correct and incorrect. Aggregate invariance does not establish question-level robustness.",
              "No model/type correctness or completeness middle-versus-edges interval excludes zero. These results do not establish "
              "a universal middle-position penalty for answer quality.",
              "", "Limits:",
              "These are behavioral citation/answer measurements, not attention maps or evidence of a particular internal mechanism. "
              "Each order has one sampled response under a matched seed; repeated seeds were not evaluated. "
              "Bootstrap intervals resample source documents, not independent responses, and do not include judge or training-seed uncertainty. "
              "Comparisons are exploratory, without multiple-comparison correction.",
              f'Identical final-answer strings with conflicting correctness/completeness across positions: '
              f'{len(stats["identical_answer_score_disagreements"])}. This exact-match check does not validate paraphrases or the rubric.',
              "Citation stability ignores citation-list order. Correctness stability does not imply semantically identical answers.",
              f'changed_questions.jsonl contains {len(changed)} model/type/question cases, including '
              f'{sum(r["correctness_changed"] for r in changed)} with correctness flips. Cases are diagnostic examples, not unresolved judge reviews.']
    (out / "insights.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote three PNGs, two LaTeX tables, analysis.json, insights.txt and {len(changed)} changed cases to {out}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    generate(Path(__file__).resolve().parent / "page_order", args.bootstrap)
