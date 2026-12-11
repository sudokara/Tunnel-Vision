#!/usr/bin/env python3
"""Build the final-poster page-masking figure: correctness vs. masking variant
(original/sham/mask-distractors/mask-irrelevant-page/mask-gold), across
frozen/clean-SFT/distractor-SFT/DPO, from saved local predictions and judgments.
No inference, judging, or source-result edits occur here.
"""
import argparse
import csv
import json
import os
import sys
import textwrap
from collections import defaultdict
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

CONDITIONS = ["frozen", "clean_sft", "distractor_sft", "distractor_sft_dpo"]
CONDITION_LABELS = {"frozen": "Frozen", "clean_sft": "Clean-SFT",
                    "distractor_sft": "Distractor-SFT", "distractor_sft_dpo": "Distractor-SFT + DPO"}
COLORS = {"frozen": "#9199a2", "clean_sft": "#78968b", "distractor_sft": "#a08cba", "distractor_sft_dpo": "#28689b"}
MARKERS = {"frozen": "o", "clean_sft": "s", "distractor_sft": "D", "distractor_sft_dpo": "^"}
VARIANTS = ["original", "sham", "mask_distractors", "mask_page", "mask_gold"]
VARIANT_LABELS = {"original": "Original", "sham": "Sham\n(no-op)", "mask_distractors": "Mask\ndistractors",
                  "mask_page": "Mask random\nirrelevant page", "mask_gold": "Mask\ngold page"}


def mask_bucket(example_id):
    mask = example_id.split("__")[2]
    return "mask_page" if mask.startswith("mask_page_") else mask


def load_run(path):
    path = Path(path)
    meta = json.loads((path / "run.json").read_text())
    manifest = read_jsonl(path / "manifest.jsonl")
    assert digest(manifest) == meta["config"]["manifest_hash"], f"{path}: manifest hash mismatch"
    predictions = latest_records(path / "predictions.jsonl")
    judges = latest_records(path / "judgments.jsonl") if (path / "judgments.jsonl").exists() else {}
    questions = {q["example_id"]: q for q in manifest}
    for key, p in predictions.items():
        assert p["run_fingerprint"] == meta["run_fingerprint"], f"{path}: prediction fingerprint mismatch"
        assert key[0] in questions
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


def measurements(run, key):
    p = run["predictions"][key]
    q = run["questions"][key[0]]
    out = {"variant": mask_bucket(key[0]), "source_document_ids": q["source_document_ids"]}
    j = run["judges"].get(key)
    if j is not None and not j["needs_review"]:
        out["correctness"] = float(j["correct"])
        out["completeness"] = j["completeness"]
    else:
        out["correctness"] = None
        out["completeness"] = None
    return out


def interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])] if len(values) > 1 else [float(values[0])] * 2


def document_bootstrap(rows, metric, repetitions, seed):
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
        parser.add_argument(f"--{condition.replace('_', '-')}-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "final_poster")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    runs = {c: load_run(getattr(args, f"{c}_dir")) for c in CONDITIONS}

    all_rows = {c: [] for c in CONDITIONS}
    for c, run in runs.items():
        for key in sorted(run["predictions"]):
            if not valid_answer(run, key):
                continue
            all_rows[c].append({"key": key, **measurements(run, key)})

    judged_counts = {c: sum(r["correctness"] is not None for r in rows) for c, rows in all_rows.items()}
    with (out / "masking_run_coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Condition", "Saved", "Valid answers", "Judged (resolved)"])
        for c in CONDITIONS:
            writer.writerow([CONDITION_LABELS[c], str(len(runs[c]["predictions"])),
                             str(len(all_rows[c])), str(judged_counts[c])])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "semibold",
                         "axes.edgecolor": "#59616a", "grid.color": "#e5e9ed", "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5.2))
    stats = {}
    ax.set_ylim(-0.025, 1.025)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel("Answer correctness")
    ax.grid(axis="y")
    xs = list(range(len(VARIANTS)))
    ax.set_xticks(xs, [VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_xlabel("Masking intervention")
    for c in CONDITIONS:
        ys, cis = [], []
        for variant in VARIANTS:
            subset = [r for r in all_rows[c] if r["variant"] == variant]
            result = document_bootstrap(subset, "correctness", args.bootstrap, args.seed)
            stats[(c, variant)] = result
            ys.append(result["mean"] if result else None)
            cis.append(result["ci"] if result else None)
        jitter = (CONDITIONS.index(c) - 1.5) * 0.08
        xvals = [x + jitter for x, y in zip(xs, ys) if y is not None]
        yvals = [y for y in ys if y is not None]
        yerr = [[y - ci[0] for y, ci in zip(ys, cis) if y is not None],
                [ci[1] - y for y, ci in zip(ys, cis) if y is not None]]
        ax.errorbar(xvals, yvals, yerr=yerr, color=COLORS[c], marker=MARKERS[c], markersize=8,
                    markerfacecolor="white", markeredgewidth=1.8, capsize=4, linewidth=1.8, zorder=4)
    ax.axvspan(3.5, 4.5, color="#f0453a", alpha=0.06, zorder=0)
    handles = [Line2D([], [], marker=MARKERS[c], color=COLORS[c], markerfacecolor="white",
                      linestyle="none", markersize=7, label=CONDITION_LABELS[c]) for c in CONDITIONS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Causal effect of masking the gold-evidence page on answer correctness", y=0.98, fontsize=13)
    fig.text(0.5, 0.11, "Points are means with 95% source-document bootstrap intervals.",
             ha="center", fontsize=9, color="#59616a")
    fig.tight_layout(rect=[0, 0.17, 1, 0.93])
    fig.savefig(out / "figure6_masking.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    write_json(out / "masking_analysis.json", {
        "conditions": {c: str(runs[c]["path"]) for c in CONDITIONS},
        "valid_answers": {c: len(all_rows[c]) for c in CONDITIONS},
        "judged_resolved": judged_counts,
        "bootstrap": {"unit": "source_document", "repetitions": args.bootstrap, "seed": args.seed},
        "stats": {f"{c}|{variant}": v for (c, variant), v in stats.items()},
    })

    readme = """# Final poster: page-masking figure

    Generated from four independently saved runs (frozen, clean-SFT, distractor-SFT,
    distractor-SFT + DPO), each run across 5 masking variants (original, sham no-op,
    mask-distractors, mask-random-irrelevant-page, mask-gold-page) on the same
    32-question panel. No inference, judging, or source-result edits occur in this
    script.

    ## Outputs

    - `figure6_masking.png`: correctness vs. masking intervention, one series per
      condition, 95% source-document bootstrap intervals. The mask-gold-page column
      is highlighted.
    - `masking_run_coverage.csv`: saved/valid/judged counts per condition.
    - `masking_analysis.json`: full per-condition/variant bootstrap stats for
      reproducibility.

    ## Reproduce

    ```bash
    python3 final_poster/generate_figure6_masking.py \\
      --frozen-dir RUN_DIR --clean-sft-dir RUN_DIR \\
      --distractor-sft-dir RUN_DIR --distractor-sft-dpo-dir RUN_DIR
    ```
    """
    (out / "MASKING_README.md").write_text(textwrap.dedent(readme))
    print(json.dumps({"valid_answers": {c: len(all_rows[c]) for c in CONDITIONS},
                      "judged_resolved": judged_counts, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
