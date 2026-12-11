#!/usr/bin/env python3
"""Build the final-poster Figure 4 (correctness/evidence F1 vs. distractor count and
gold-evidence position, across frozen/clean-SFT/distractor-SFT/distractor-SFT+DPO) and
the Section 5.5 DPO error-category breakdown, from saved local predictions and judgments.
No inference, judging, or source-result edits occur here.
"""
import argparse
import csv
import json
import math
import os
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "final_poster/.mpl-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tunnel_vision.common import digest, latest_records, read_jsonl, write_json
from tunnel_vision.summarize import evidence_scores

CONDITIONS = ["frozen", "clean_sft", "distractor_sft", "distractor_sft_dpo"]
CONDITION_LABELS = {"frozen": "Frozen", "clean_sft": "Clean-SFT",
                    "distractor_sft": "Distractor-SFT", "distractor_sft_dpo": "Distractor-SFT + DPO"}
COLORS = {"frozen": "#9199a2", "clean_sft": "#78968b", "distractor_sft": "#a08cba", "distractor_sft_dpo": "#28689b"}
MARKERS = {"frozen": "o", "clean_sft": "s", "distractor_sft": "D", "distractor_sft_dpo": "^"}
DISTRACTOR_COUNTS = [0, 1, 2, 4]
GOLD_POSITIONS = ["beginning", "middle", "end"]
SHARED_CONFIG_FIELDS = ["model_id", "model_revision", "precision", "responses", "response_seed",
                        "max_new_tokens", "max_context_tokens", "max_image_tokens", "temperature",
                        "top_p", "attn_implementation", "prompt_variant"]


def load_run(path):
    path = Path(path)
    meta = json.loads((path / "run.json").read_text())
    manifest = read_jsonl(path / "manifest.jsonl")
    assert digest(manifest) == meta["config"]["manifest_hash"], f"{path}: manifest hash mismatch"
    predictions = latest_records(path / "predictions.jsonl")
    judges = latest_records(path / "judgments.jsonl") if (path / "judgments.jsonl").exists() else {}
    human_path = path / "human_judgments.jsonl"
    if human_path.exists():
        for key, j in latest_records(human_path).items():
            if key in predictions and j.get("prediction_hash") == digest(predictions[key]):
                judges[key] = j
    questions = {q["example_id"]: q for q in manifest}
    for key, p in predictions.items():
        assert p["run_fingerprint"] == meta["run_fingerprint"], f"{path}: prediction fingerprint mismatch"
        assert key[0] in questions and key[1] < meta["config"]["responses"]
    for key, j in judges.items():
        assert key in predictions and j["prediction_hash"] == digest(predictions[key]), f"{path}: stale judgment"
    judge_config = None
    if (path / "judge_config.json").exists():
        judge_config = json.loads((path / "judge_config.json").read_text())["config"]
    return {"path": path, "meta": meta, "questions": questions, "predictions": predictions,
            "judges": judges, "judge_config": judge_config}


def valid_answer(run, key):
    p = run["predictions"].get(key)
    return p is not None and p["status"] == "ok" and bool(p.get("final_answer"))


def resolved(run, key):
    j = run["judges"].get(key)
    return bool(j and not j["needs_review"])


def citation_category(predicted_page_ids, question):
    """Classify a response's citations relative to the gold/added-page sets (Section 5.5)."""
    predicted = set(predicted_page_ids)
    gold = set(question["gold_page_ids"])
    added = set(question.get("context_page_ids", [])) - gold
    cites_added = bool(predicted & added)
    exact_gold = predicted == gold
    return {"cites_added_page": cites_added, "exact_gold_set": exact_gold}


def measurements(run, key):
    p = run["predictions"][key]
    q = run["questions"][key[0]]
    ev = evidence_scores(p.get("predicted_page_ids", []), q["gold_page_ids"])
    out = {"evidence_f1": ev["evidence_f1"], "evidence_exact": ev["evidence_exact"],
           "num_distractors": q["num_distractors"], "gold_position": q.get("gold_position", "gold_only"),
           "source_document_ids": q["source_document_ids"]}
    j = run["judges"].get(key)
    if j is not None and not j["needs_review"]:
        out["correctness"] = float(j["correct"])
        out["completeness"] = j["completeness"]
        out.update(citation_category(p.get("predicted_page_ids", []), q))
    else:
        out["correctness"] = None
        out["completeness"] = None
    return out


def interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])] if len(values) > 1 else [float(values[0])] * 2


def document_bootstrap(rows, metric, repetitions, seed):
    """Cluster-resample by source document; skip entirely if the metric is unmeasured (judge pending)."""
    rows = [r for r in rows if r[metric] is not None]
    if not rows:
        return None
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[tuple(r["source_document_ids"])].append(i)
    docs = list(groups.values())
    values = np.array([r[metric] for r in rows], dtype=float)
    mean = float(values.mean())
    if len(docs) < 2:
        return {"mean": mean, "ci": [mean, mean], "n": len(rows)}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repetitions):
        indices = np.concatenate([docs[i] for i in rng.integers(0, len(docs), len(docs))])
        samples.append(values[indices].mean())
    return {"mean": mean, "ci": interval(np.array(samples)), "n": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for condition in CONDITIONS:
        parser.add_argument(f"--{condition.replace('_', '-')}-dir", type=Path, required=True,
                            help=f"Run directory for the {CONDITION_LABELS[condition]} condition "
                                 "(must contain run.json, manifest.jsonl, predictions.jsonl, "
                                 "and judgments.jsonl once judged).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "final_poster")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    runs = {c: load_run(getattr(args, f"{c}_dir")) for c in CONDITIONS}
    question_sets = {c: set(r["questions"]) for c, r in runs.items()}
    assert len(set(map(frozenset, question_sets.values()))) == 1, \
        "Conditions must share the exact same planned question set for a fair comparison"
    judge_configs = {c: r["judge_config"] for c, r in runs.items() if r["judge_config"] is not None}
    assert len(set(json.dumps(jc, sort_keys=True) for jc in judge_configs.values())) <= 1, \
        "Judge configurations differ across conditions; results are not comparable"
    for c, r in runs.items():
        config = r["meta"]["config"]
        for field in SHARED_CONFIG_FIELDS:
            if field in config:
                reference = runs["frozen"]["meta"]["config"].get(field)
                assert config[field] == reference, f"{c}: decoding setting '{field}' differs from frozen condition"

    # One measurement row per (condition, question, sample).
    all_rows = {c: [] for c in CONDITIONS}
    for c, run in runs.items():
        for key in sorted(run["predictions"]):
            if not valid_answer(run, key):
                continue
            all_rows[c].append({"key": key, **measurements(run, key)})

    judged_counts = {c: sum(r["correctness"] is not None for r in rows) for c, rows in all_rows.items()}
    coverage_rows = [[CONDITION_LABELS[c], str(len(runs[c]["questions"])), str(len(runs[c]["predictions"])),
                     str(len(all_rows[c])), str(judged_counts[c])] for c in CONDITIONS]
    with (out / "run_coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Condition", "Planned", "Saved", "Valid answers", "Judged (resolved)"])
        writer.writerows(coverage_rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "semibold",
                         "axes.edgecolor": "#59616a", "grid.color": "#e5e9ed", "axes.axisbelow": True})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7))
    stats = {}
    for row, metric in enumerate(["correctness", "evidence_f1"]):
        for col, (title, groups) in enumerate([("Distractor count", DISTRACTOR_COUNTS),
                                                ("Gold-evidence position", GOLD_POSITIONS)]):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(title, pad=13)
            ax.set_ylim(-0.025, 1.025)
            ax.set_yticks([0, 0.5, 1])
            ax.set_ylabel("Answer correctness" if row == 0 else "Evidence F1")
            ax.grid(axis="y")
            xs = list(range(len(groups)))
            if col == 0:
                ax.set_xticks(xs, [str(g) for g in groups])
                ax.set_xlabel("Added distractor pages")
            else:
                ax.set_xticks(xs, [g.capitalize() for g in groups])
                ax.set_xlabel("Gold-evidence position")
            any_measured = False
            for c in CONDITIONS:
                for x, group in zip(xs, groups):
                    if col == 0:
                        subset = [r for r in all_rows[c] if r["num_distractors"] == group]
                    else:
                        subset = [r for r in all_rows[c] if r["gold_position"] == group]
                    result = document_bootstrap(subset, metric, args.bootstrap, args.seed)
                    stats[(c, metric, title, group)] = result
                    if result is None:
                        continue
                    any_measured = True
                    y, ci = result["mean"], result["ci"]
                    jitter = (CONDITIONS.index(c) - 1.5) * 0.06
                    ax.errorbar([x + jitter], [y], yerr=[[y - ci[0]], [ci[1] - y]], color=COLORS[c],
                                marker=MARKERS[c], markersize=7, markerfacecolor="white",
                                markeredgewidth=1.8, capsize=4, linewidth=1.7, zorder=4)
            if metric == "correctness" and not any_measured:
                ax.text(0.5, 0.5, "Awaiting judge results", ha="center", va="center",
                        color="#9199a2", fontsize=11, transform=ax.transAxes)
    handles = [Line2D([], [], marker=MARKERS[c], color=COLORS[c], markerfacecolor="white",
                      linestyle="none", markersize=7, label=CONDITION_LABELS[c]) for c in CONDITIONS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Correctness and evidence F1 by distractor count and gold-evidence position", y=0.995, fontsize=13)
    fig.text(0.5, 0.045, "Points are means with 95% source-document bootstrap intervals; no curves are interpolated.",
             ha="center", fontsize=9, color="#59616a")
    fig.tight_layout(rect=[0, 0.12, 1, 0.96], h_pad=2.0, w_pad=2.0)
    fig.savefig(out / "figure4.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Section 5.5: DPO error-category breakdown, distractor-SFT vs distractor-SFT+DPO only.
    category_rows = []
    for c in ("distractor_sft", "distractor_sft_dpo"):
        judged = [r for r in all_rows[c] if r["correctness"] is not None]
        if not judged:
            category_rows.append([CONDITION_LABELS[c], "0", "awaiting judge results", "", "", ""])
            continue
        counts = Counter()
        for r in judged:
            correct, cites_added, exact_gold = bool(r["correctness"]), r["cites_added_page"], r["exact_gold_set"]
            if correct and exact_gold:
                counts["correct_exact_gold"] += 1
            elif correct:
                counts["correct_extra_citations"] += 1
            elif cites_added:
                counts["incorrect_distractor_driven"] += 1
            elif exact_gold:
                counts["incorrect_despite_gold_citations"] += 1
            else:
                counts["incorrect_other"] += 1
        n = len(judged)
        category_rows.append([CONDITION_LABELS[c], str(n)] +
                             [f"{counts[k]} ({100*counts[k]/n:.1f}%)" for k in
                              ("correct_exact_gold", "correct_extra_citations",
                               "incorrect_despite_gold_citations", "incorrect_distractor_driven")])
    with (out / "dpo_error_categories.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Condition", "N judged", "Correct, exact gold citations", "Correct, extra citations",
                        "Wrong despite gold citations", "Wrong, distractor-driven"])
        writer.writerows(category_rows)

    write_json(out / "analysis.json", {
        "conditions": {c: str(runs[c]["path"]) for c in CONDITIONS},
        "planned_questions": len(question_sets["frozen"]),
        "valid_answers": {c: len(all_rows[c]) for c in CONDITIONS},
        "judged_resolved": judged_counts,
        "bootstrap": {"unit": "source_document", "repetitions": args.bootstrap, "seed": args.seed},
        "shared_config": {f: runs["frozen"]["meta"]["config"].get(f) for f in SHARED_CONFIG_FIELDS},
    })

    readme = f"""# Final poster: Figure 4 and DPO error categories

    Generated from four independently saved runs (frozen, clean-SFT, distractor-SFT,
    distractor-SFT + DPO) on the same held-out question set. No inference, judging,
    or source-result edits occur in this script.

    ## Before this will show real correctness panels

    Each condition needs a judged `judgments.jsonl` (via `tunnel_vision.judge`) in its
    run directory. Until then, `figure4.png`'s correctness row reads "Awaiting judge
    results" rather than fabricating points — evidence F1 does not need the judge and
    is always populated from `predictions.jsonl` alone.

    ## Outputs

    - `figure4.png`: 2x2 panel, correctness/evidence F1 vs. distractor count/gold position,
      one series per condition, 95% source-document bootstrap intervals.
    - `dpo_error_categories.csv`: Section 5.5 breakdown (correct w/ exact gold citations,
      correct w/ extra citations, wrong despite gold citations, wrong + distractor-driven)
      for distractor-SFT vs. distractor-SFT+DPO.
    - `run_coverage.csv`: planned/saved/valid/judged counts per condition.
    - `analysis.json`: full config, bootstrap settings, and per-condition paths for reproducibility.

    ## Reproduce

    ```bash
    python3 -m pip install -r midreport/requirements-report.txt
    python3 final_poster/generate_figure4.py \\
      --frozen-dir RUN_DIR --clean-sft-dir RUN_DIR \\
      --distractor-sft-dir RUN_DIR --distractor-sft-dpo-dir RUN_DIR
    ```

    All four run directories must share the exact same planned question set and
    decoding settings (model, precision, token budgets, temperature/top-p, prompt
    variant) — the script asserts this rather than silently comparing mismatched runs.
    """
    (out / "README.md").write_text(textwrap.dedent(readme))
    print(json.dumps({"planned_questions": len(question_sets["frozen"]), "valid_answers": {c: len(all_rows[c]) for c in CONDITIONS},
                      "judged_resolved": judged_counts, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
