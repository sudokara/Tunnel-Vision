"""Render the base-vs-strategy comparison from score.py's scores.csv as bar charts.

Always written:
  accuracy_<dataset>.png        -- accuracy %, base vs strategy, 95% CIs (one subplot/model,
                                    x-axis = condition groups: Aligned/Conflicting/Overall etc.)
  length_<dataset>.png          -- mean reasoning length (tokens), base vs strategy (one subplot/model)
  accuracy_by_model_<dataset>.png -- same accuracy comparison but laid out like the paper's actual
                                    Figure 8 (one panel, x-axis = models, not condition groups)

perception only, written if visual-distractor sub-groups are present (see score.py's groups_for):
  accuracy_by_semantic_<dataset>.png -- accuracy by aligned/conflicting/irrelevant (Fig. 4 analog)
  length_by_count_<dataset>.png      -- reasoning length by distractor count 1-4 (Fig. 10 analog)

Usage:
  python -m repl.plot --scores-csv reports/pilot/waterbirds/scores.csv --out reports/pilot/waterbirds
  python -m repl.plot --scores-csv reports/pilot/perception/scores.csv --out reports/pilot/perception
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# dataviz skill's validated default categorical palette, slots 1-2 (light mode) -- this pair is
# documented as passing every adjacent-pair CVD/contrast gate, so it's used as-is, unvalidated-by-us.
BASE_COLOR = "#2a78d6"      # slot 1, blue
STRATEGY_COLOR = "#eb6834"  # slot 2, orange
TEXT_COLOR = "#0b0b0b"
GRID_COLOR = "#d8d8d4"
# slots 1-3 (blue/orange/aqua): the palette's first three slots are the ones documented as passing
# all-pairs CVD/contrast validation (not just adjacent pairs), which matters here since every line
# in the scaling plot sits in the same axes at once, not just neighboring bars.
CONDITION_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

PRIMARY_GROUPS = {
    "waterbirds": ["Aligned", "Conflicting", "Overall"],
    "perception": ["original", "typographic", "visual", "Overall"],
}
DISPLAY = {"qwen3": "Qwen3-VL-8B-Thinking", "glm": "GLM-4.1V-9B-Thinking",
           "intern": "Intern-S1-mini", "onevision": "R1-OneVision-7B-RL"}


def load_scores(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def grouped_bar(ax, groups, base_vals, base_err, strat_vals, strat_err, ylabel, fmt="{:.1f}"):
    x = range(len(groups))
    w = 0.35
    b1 = ax.bar([i - w / 2 for i in x], base_vals, width=w, yerr=base_err, capsize=3,
                color=BASE_COLOR, label="base", zorder=3)
    b2 = ax.bar([i + w / 2 for i in x], strat_vals, width=w, yerr=strat_err, capsize=3,
                color=STRATEGY_COLOR, label="strategy", zorder=3)
    for bars, vals in ((b1, base_vals), (b2, strat_vals)):
        for bar, v in zip(bars, vals):
            if v is None:
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(v),
                     ha="center", va="bottom", fontsize=8, color=TEXT_COLOR)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def make_figure(rows, dataset, value_key, err_keys, ylabel, title_suffix, out_path, fmt="{:.1f}"):
    # only groups actually present -- e.g. a smoke test without visual distractors shouldn't try to
    # plot an empty "visual" column (matplotlib's bar() can't take None heights)
    present = {r["group"] for r in rows}
    groups = [g for g in PRIMARY_GROUPS[dataset] if g in present]
    by_model_decoding = defaultdict(list)
    for r in rows:
        by_model_decoding[(r["model"], r["decoding"])].append(r)
    panels = sorted(by_model_decoding)
    if not panels:
        print(f"no rows for {dataset}, skipping {out_path.name}")
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), squeeze=False)
    axes = axes[0]
    for ax, (model, decoding) in zip(axes, panels):
        idx = {r["group"]: r for r in by_model_decoding[(model, decoding)]}
        base_vals, strat_vals, base_err, strat_err = [], [], [], []
        for g in groups:
            b, s = idx.get(g), idx.get(g)  # same row set for both prompts; filtered by prompt below
            b = next((r for r in by_model_decoding[(model, decoding)] if r["group"] == g and r["prompt"] == "base"), None)
            s = next((r for r in by_model_decoding[(model, decoding)] if r["group"] == g and r["prompt"] == "strategy"), None)
            base_vals.append(float(b[value_key]) if b else None)
            strat_vals.append(float(s[value_key]) if s else None)
            if err_keys and b:
                base_err.append([[float(b[value_key]) - float(b[err_keys[0]])], [float(b[err_keys[1]]) - float(b[value_key])]])
            if err_keys and s:
                strat_err.append([[float(s[value_key]) - float(s[err_keys[0]])], [float(s[err_keys[1]]) - float(s[value_key])]])
        # matplotlib yerr wants shape (2, N); only pass it through if every group had a CI
        base_yerr = None
        strat_yerr = None
        if err_keys and len(base_err) == len(groups) and len(strat_err) == len(groups):
            base_yerr = [[e[0][0] for e in base_err], [e[1][0] for e in base_err]]
            strat_yerr = [[e[0][0] for e in strat_err], [e[1][0] for e in strat_err]]
        grouped_bar(ax, groups, base_vals, base_yerr, strat_vals, strat_yerr, ylabel, fmt)
        ax.set_title(f"{DISPLAY.get(model, model)}\n({decoding})", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{dataset} -- {title_suffix}", y=1.08, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def model_label_for(model):
    return DISPLAY.get(model, model)


def ci_err(row):
    if not row:
        return None
    acc = float(row["acc"])
    return [[acc - float(row["ci_lo"])], [float(row["ci_hi"]) - acc]]


def stack_err(errs):
    if any(e is None for e in errs):
        return None
    return [[e[0][0] for e in errs], [e[1][0] for e in errs]]


def make_cross_dataset_figure(rows_by_dataset, value_key, err_keys, ylabel, title, out_path, fmt="{:.1f}"):
    """Combine multiple datasets' 'Overall' rows into one chart, x-axis = dataset, one subplot/model.
    Use when there's only one (or few) models -- the per-dataset 'by_model' chart degenerates to a
    single bar-pair per dataset in that case, so this merges those into one figure instead of several
    near-empty ones."""
    overall = []
    for dataset, rows in rows_by_dataset.items():
        for r in rows:
            if r["group"] == "Overall":
                overall.append({**r, "dataset": dataset})
    by_panel = defaultdict(dict)  # (model, decoding) -> dataset -> {prompt: row}
    for r in overall:
        by_panel[(r["model"], r["decoding"])].setdefault(r["dataset"], {})[r["prompt"]] = r
    panels = sorted(by_panel)
    if not panels:
        print(f"no Overall rows across datasets, skipping {out_path.name}")
        return
    datasets = sorted({d for p in by_panel.values() for d in p})

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), squeeze=False)
    for ax, key in zip(axes[0], panels):
        dmap = by_panel[key]
        base_rows = [dmap.get(d, {}).get("base") for d in datasets]
        strat_rows = [dmap.get(d, {}).get("strategy") for d in datasets]
        base_vals = [float(r[value_key]) if r else None for r in base_rows]
        strat_vals = [float(r[value_key]) if r else None for r in strat_rows]
        base_yerr = strat_yerr = None
        if err_keys:
            base_yerr = stack_err([ci_err(r) for r in base_rows])
            strat_yerr = stack_err([ci_err(r) for r in strat_rows])
        grouped_bar(ax, datasets, base_vals, base_yerr, strat_vals, strat_yerr, ylabel, fmt)
        ax.set_title(f"{model_label_for(key[0])}\n({key[1]})", fontsize=10)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, y=1.08, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def make_scaling_figure(rows, dataset, out_dir):
    """Accuracy vs. reasoning length, binned by reasoning-length quantile, one line per distractor
    condition -- in the style of the paper's test-time-scaling figures (their Fig. 1/3/5). Built from
    score.py's write_scaling_csv, which bins our single greedy sample per question by its own
    reasoning length rather than the paper's multiple-sample test-time-compute sweep.

    Writes one PNG per (model, decoding, prompt) -- e.g. scaling_<dataset>_base.png,
    scaling_<dataset>_strategy.png -- instead of one wide combined image, so each fits a single
    column without needing a page-spanning figure*."""
    by_panel = defaultdict(lambda: defaultdict(list))  # (model, decoding, prompt) -> condition -> rows
    for r in rows:
        by_panel[(r["model"], r["decoding"], r["prompt"])][r["condition"]].append(r)
    panels = sorted(by_panel)
    if not panels:
        print(f"no scaling rows for {dataset}, skipping scaling_{dataset}_*.png")
        return []

    multi_model = len({p[0] for p in panels}) > 1
    written = []
    for model, decoding, prompt in panels:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        for i, cond in enumerate(sorted(by_panel[(model, decoding, prompt)])):
            crows = sorted(by_panel[(model, decoding, prompt)][cond], key=lambda r: int(r["bucket"]))
            xs = [float(r["mean_tokens"]) for r in crows]
            ys = [float(r["acc"]) for r in crows]
            lo = [max(0.0, float(r["acc"]) - float(r["ci_lo"])) for r in crows]
            hi = [max(0.0, float(r["ci_hi"]) - float(r["acc"])) for r in crows]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, linewidth=1.5,
                        color=CONDITION_COLORS[i % len(CONDITION_COLORS)], label=cond)
        ax.set_xlabel("reasoning length (tokens)")
        ax.set_ylabel("accuracy (%)")
        ax.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_title(f"{dataset} -- {model_label_for(model)} -- {prompt} ({decoding})", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()

        fname = f"scaling_{dataset}_{model}_{prompt}.png" if multi_model else f"scaling_{dataset}_{prompt}.png"
        out_path = out_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out_path}")
        written.append(out_path)
    return written


def make_paper_style_accuracy_figure(rows, dataset, out_path):
    """One panel, x-axis = models -- matches the paper's actual Figure 8 layout (we originally
    faceted by model with condition-groups on the x-axis instead; this is the other orientation)."""
    by_model = defaultdict(dict)
    for r in rows:
        if r["group"] == "Overall":
            by_model[r["model"]][r["prompt"]] = r
    models = sorted(by_model)
    if not models:
        print(f"no Overall rows for {dataset}, skipping {out_path.name}")
        return

    base_rows = [by_model[m].get("base") for m in models]
    strat_rows = [by_model[m].get("strategy") for m in models]
    base_vals = [float(r["acc"]) if r else None for r in base_rows]
    strat_vals = [float(r["acc"]) if r else None for r in strat_rows]
    base_yerr = stack_err([ci_err(r) for r in base_rows])
    strat_yerr = stack_err([ci_err(r) for r in strat_rows])

    fig, ax = plt.subplots(figsize=(1.8 * len(models) + 2, 4))
    grouped_bar(ax, [model_label_for(m) for m in models], base_vals, base_yerr, strat_vals, strat_yerr,
                "accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{dataset} -- accuracy by model, base vs strategy (paper Fig. 8 layout)", y=1.1, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def sub_groups(rows, prefix):
    return {r["group"][len(prefix):] for r in rows if r["group"].startswith(prefix)}


def make_semantic_figure(rows, dataset, out_path):
    """Fig. 4 analog: accuracy by distractor semantic (aligned/conflicting/irrelevant), one subplot/model."""
    order = [s for s in ("aligned", "conflicting", "irrelevant") if s in sub_groups(rows, "visual:")]
    if not order:
        print(f"no visual:<semantic> groups for {dataset}, skipping {out_path.name}")
        return
    groups = [f"visual:{s}" for s in order]
    by_panel = defaultdict(list)
    for r in rows:
        if r["group"] in groups:
            by_panel[(r["model"], r["decoding"])].append(r)
    panels = sorted(by_panel)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), squeeze=False)
    for ax, key in zip(axes[0], panels):
        prow = by_panel[key]
        base_rows = [next((r for r in prow if r["group"] == g and r["prompt"] == "base"), None) for g in groups]
        strat_rows = [next((r for r in prow if r["group"] == g and r["prompt"] == "strategy"), None) for g in groups]
        base_vals = [float(r["acc"]) if r else None for r in base_rows]
        strat_vals = [float(r["acc"]) if r else None for r in strat_rows]
        grouped_bar(ax, order, base_vals, stack_err([ci_err(r) for r in base_rows]),
                    strat_vals, stack_err([ci_err(r) for r in strat_rows]), "accuracy (%)")
        ax.set_title(f"{model_label_for(key[0])}\n({key[1]})", fontsize=10)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{dataset} -- accuracy by distractor semantic (Fig. 4 analog)", y=1.08, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def make_count_length_figure(rows, dataset, out_path):
    """Fig. 10 analog: mean reasoning length by distractor count (visual:n1..n4), one subplot/model."""
    present = sub_groups(rows, "visual:n")
    try:
        order = sorted(present, key=int)
    except ValueError:
        order = sorted(present)
    if not order:
        print(f"no visual:n<count> groups for {dataset}, skipping {out_path.name}")
        return
    groups = [f"visual:n{n}" for n in order]
    labels = [f"n={n}" for n in order]
    by_panel = defaultdict(list)
    for r in rows:
        if r["group"] in groups:
            by_panel[(r["model"], r["decoding"])].append(r)
    panels = sorted(by_panel)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4), squeeze=False)
    for ax, key in zip(axes[0], panels):
        prow = by_panel[key]
        base_vals, strat_vals = [], []
        for g in groups:
            b = next((r for r in prow if r["group"] == g and r["prompt"] == "base"), None)
            s = next((r for r in prow if r["group"] == g and r["prompt"] == "strategy"), None)
            base_vals.append(float(b["mean_tokens"]) if b else None)
            strat_vals.append(float(s["mean_tokens"]) if s else None)
        grouped_bar(ax, labels, base_vals, None, strat_vals, None, "mean reasoning length (tokens)", fmt="{:.0f}")
        ax.set_title(f"{model_label_for(key[0])}\n({key[1]})", fontsize=10)

    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{dataset} -- reasoning length by distractor count (Fig. 10 analog)", y=1.08, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-csv", nargs="+", required=True,
                    help="one path for the normal per-dataset charts; multiple paths (one per "
                         "dataset) with --cross-dataset-only for the combined chart")
    ap.add_argument("--out", required=True, help="output directory for the PNGs")
    ap.add_argument("--cross-dataset-only", action="store_true",
                    help="skip the per-dataset charts; only produce accuracy_by_dataset.png and "
                         "length_by_dataset.png, combining all given --scores-csv files (x-axis = "
                         "dataset instead of model) -- use when you only have one or two models, "
                         "where the per-dataset 'by_model' chart is just a single bar-pair")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cross_dataset_only:
        rows_by_dataset = {}
        for path in args.scores_csv:
            rows = load_scores(path)
            if rows:
                rows_by_dataset[rows[0]["dataset"]] = rows
        if not rows_by_dataset:
            raise SystemExit(f"no rows in any of {args.scores_csv}")
        make_cross_dataset_figure(rows_by_dataset, "acc", ("ci_lo", "ci_hi"), "accuracy (%)",
                                   "accuracy by dataset, base vs strategy (95% CI)",
                                   out_dir / "accuracy_by_dataset.png")
        make_cross_dataset_figure(rows_by_dataset, "mean_tokens", None, "mean reasoning length (tokens)",
                                   "reasoning length by dataset, base vs strategy",
                                   out_dir / "length_by_dataset.png", fmt="{:.0f}")
        return

    rows = load_scores(args.scores_csv[0])
    if not rows:
        raise SystemExit(f"no rows in {args.scores_csv[0]}")
    dataset = rows[0]["dataset"]

    make_figure(rows, dataset, "acc", ("ci_lo", "ci_hi"), "accuracy (%)",
                "accuracy, base vs strategy (95% CI)", out_dir / f"accuracy_{dataset}.png")
    make_figure(rows, dataset, "mean_tokens", None, "mean reasoning length (tokens)",
                "reasoning length, base vs strategy", out_dir / f"length_{dataset}.png", fmt="{:.0f}")
    make_paper_style_accuracy_figure(rows, dataset, out_dir / f"accuracy_by_model_{dataset}.png")
    if dataset == "perception":
        make_semantic_figure(rows, dataset, out_dir / f"accuracy_by_semantic_{dataset}.png")
        make_count_length_figure(rows, dataset, out_dir / f"length_by_count_{dataset}.png")

    scaling_path = Path(args.scores_csv[0]).parent / f"scaling_{dataset}.csv"
    if scaling_path.exists():
        make_scaling_figure(load_scores(scaling_path), dataset, out_dir)


if __name__ == "__main__":
    main()
