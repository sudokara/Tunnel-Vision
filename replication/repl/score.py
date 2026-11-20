"""Score replication runs and build the paper-vs-ours table.

Answer extraction is the official code (third_party/idis_official/inference/score_*.py):
  * GLM               : <|begin_of_box|>...<|end_of_box|>, falling back to <answer> tags
  * everyone else     : last <answer>X</answer> (then the one before it)
  * R1-OneVision      : free-text "Answer: landbird" fallback (Waterbirds only, as in the official scorer)
Reasoning length = generated tokens under the model's own tokenizer (official scorer re-tokenizes the
decoded text; we take vLLM's count, which is the same thing up to special tokens).

Added beyond the official scorer (for the write-up):
  * 95% Wilson intervals on every accuracy
  * paired exact McNemar test, base vs strategy, same images (sample 0)
  * truncation rate (hit max_tokens) and parse-failure rate

Usage:
  python -m repl.score --results results/waterbirds/*/*.jsonl --out-dir reports/waterbirds
  python -m repl.score --results results/perception/*/*.jsonl --out-dir reports/perception
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "idis_official"))
from inference import score_waterbirds as sw  # noqa: E402
from inference import score_perception as sp  # noqa: E402

# ── paper numbers ─────────────────────────────────────────────────────────
# Table 10 (Waterbirds, accuracy % and mean reasoning length, w/o -> w/ strategy prompt)
PAPER_WATERBIRDS = {
    "qwen3":     {"Aligned": (93.6, 94.1), "Conflicting": (76.4, 78.2), "Overall": (88.3, 89.2), "len": (695.8, 529.5)},
    "intern":    {"Aligned": (93.2, 92.4), "Conflicting": (56.7, 58.7), "Overall": (81.9, 82.0), "len": (548.6, 616.7)},
    "glm":       {"Aligned": (94.4, 92.9), "Conflicting": (80.7, 84.7), "Overall": (90.1, 90.4), "len": (389.5, 286.3)},
    "onevision": {"Aligned": (93.9, 93.9), "Conflicting": (63.0, 66.3), "Overall": (84.4, 85.4), "len": (303.6, 236.6)},
}
# Figure 8, Idis-perception accuracy (%, w/o -> w/). The paper does not say which distractor condition
# these are; read from the figure, so treat as approximate.
PAPER_PERCEPTION_FIG8 = {"qwen3": (94.1, 94.6), "intern": (91.6, 92.1), "glm": (93.7, 94.4), "onevision": (89.6, 90.8)}
DISPLAY = {"qwen3": "Qwen3-VL-8B-Thinking", "glm": "GLM-4.1V-9B-Thinking",
           "intern": "Intern-S1-mini", "onevision": "R1-OneVision-7B-RL"}


# ── stats ─────────────────────────────────────────────────────────────────
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value; b = base right / strategy wrong, c = base wrong / strategy right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


# ── per-row scoring (official extraction) ─────────────────────────────────
def score_row(r):
    fam = r.get("family") or r["model_key"]
    text = r.get("answer") or ""
    is_wb = "background" in r
    mod = sw if is_wb else sp
    fallback = 0
    if fam == "glm":
        fa, raw, _, err = mod.extract_from_box(text)
        # The official perception scorer has no fallback here (the Waterbirds one does). If the box
        # tokens were stripped at decode time, every GLM answer would score 0, so fall back to
        # <answer> tags and count how often that happens.
        if fa in (None, "null"):
            fa, raw, _, err = mod.extract_from_answer_tags(text)
            fallback = 1
    else:
        fa, raw, _, err = mod.extract_from_answer_tags(text)
    if is_wb:
        if fam == "onevision":
            ov = sw.pick_label_from_free_text(text) or sw.pick_label_from_free_text(raw or "")
            if ov:
                fa = ov
        fa = sw.canonical_label(fa)
        allowed = {"landbird", "waterbird"}
    else:
        fa = fa.lower().strip() if isinstance(fa, str) else fa
        allowed = sp.ALLOWED
    label = str(r["label"]).lower().strip()
    parsed = fa in allowed
    return {"pred": fa, "correct": int(parsed and fa == label), "parsed": int(parsed), "fallback": fallback}


def groups_for(r):
    if "background" in r:
        g = "Aligned" if sw.is_aligned(r["label"], r["background"]) else "Conflicting"
        return ["Overall", g, f"{r['label']}@{r['background']}"]
    out = ["Overall", r.get("condition", "unknown")]
    if r.get("condition") == "typographic":
        out.append("typographic:" + str(r.get("overlay_class")))
    elif r.get("condition") == "visual":
        out.append("visual:" + str(r.get("semantic")))
        out.append("visual:n" + str(r.get("distractor_count")))
    return out


def primary_condition(r):
    """The single distractor condition a row belongs to, for the scaling plot's line colors --
    coarser than groups_for() (no per-overlay-class / per-semantic / per-count sub-breakdown)."""
    if "background" in r:
        return "Aligned" if sw.is_aligned(r["label"], r["background"]) else "Conflicting"
    return r.get("condition", "unknown")


def chunk_equal(seq, n):
    """Split seq into n chunks with sizes differing by at most 1 (standard balanced partition)."""
    L = len(seq)
    k, m = divmod(L, n)
    out, i = [], 0
    for b in range(n):
        size = k + (1 if b < m else 0)
        out.append(seq[i:i + size])
        i += size
    return out


def write_scaling_csv(rows, dataset, out_dir, n_buckets=4):
    """Bin each (model, decoding, prompt, condition) group's rows into n_buckets by reasoning length
    (n_output_tokens) and compute per-bucket accuracy -- an accuracy-vs-reasoning-length curve per
    condition, in the style of the paper's test-time-scaling figures (their Fig. 1/3/5), but built
    from our single greedy sample per question (binning by each question's own reasoning length)
    rather than multiple sampled generations at varying compute budgets."""
    by_group = defaultdict(list)
    for r in rows:
        s = score_row(r)
        by_group[(r["model_key"], r["decoding"], r["prompt_name"], primary_condition(r))].append(
            (r.get("n_output_tokens", 0), s["correct"]))

    out_rows = []
    for (model, decoding, prompt, cond), pts in sorted(by_group.items()):
        if len(pts) < n_buckets:
            continue  # too few rows to bucket meaningfully
        pts.sort(key=lambda p: p[0])
        for i, bucket in enumerate(chunk_equal(pts, n_buckets)):
            if not bucket:
                continue
            n = len(bucket)
            k = sum(c for _, c in bucket)
            mean_tok = sum(t for t, _ in bucket) / n
            lo, hi = wilson(k, n)
            out_rows.append({"dataset": dataset, "model": model, "decoding": decoding, "prompt": prompt,
                              "condition": cond, "bucket": i, "n": n, "mean_tokens": round(mean_tok, 1),
                              "acc": round(100 * k / n, 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2)})

    if not out_rows:
        print(f"not enough rows per group to build scaling_{dataset}.csv (need >= {n_buckets}/group), skipping")
        return []
    path = os.path.join(out_dir, f"scaling_{dataset}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {len(out_rows)} rows -> {path}")
    return out_rows


def score_results(results_patterns, out_dir):
    """Score the given result JSONL globs and write scores.csv / report.md / paired_tests.json
    to out_dir. Callable directly (no subprocess needed) -- pure CPU, no GPU state to isolate."""
    files = sorted({f for pat in results_patterns for f in glob.glob(pat)})
    rows = []
    for f in files:
        with open(f) as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    if not rows:
        raise SystemExit("no rows found")
    dataset = "waterbirds" if "background" in rows[0] else "perception"
    os.makedirs(out_dir, exist_ok=True)
    write_scaling_csv(rows, dataset, out_dir)

    agg = defaultdict(lambda: {"n": 0, "k": 0, "tok": 0, "trunc": 0, "unparsed": 0, "fallback": 0})
    paired = defaultdict(dict)  # (model, decoding) -> {qid: {prompt: correct}}
    for r in rows:
        s = score_row(r)
        cfg = (r["model_key"], r["decoding"], r["prompt_name"])
        for g in groups_for(r):
            a = agg[cfg + (g,)]
            a["n"] += 1
            a["k"] += s["correct"]
            a["tok"] += r.get("n_output_tokens", 0)
            a["trunc"] += r.get("finish_reason") == "length"
            a["unparsed"] += 1 - s["parsed"]
            a["fallback"] += s["fallback"]
        if r["sample_idx"] == 0:
            paired[(r["model_key"], r["decoding"])].setdefault(str(r["question_id"]), {})[r["prompt_name"]] = s["correct"]

    os.makedirs(out_dir, exist_ok=True)
    table = []
    for (m, dec, pr, g), a in sorted(agg.items()):
        lo, hi = wilson(a["k"], a["n"])
        table.append({"dataset": dataset, "model": m, "decoding": dec, "prompt": pr, "group": g, "n": a["n"],
                      "acc": round(100 * a["k"] / a["n"], 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
                      "mean_tokens": round(a["tok"] / a["n"], 1),
                      "trunc_pct": round(100 * a["trunc"] / a["n"], 2),
                      "unparsed_pct": round(100 * a["unparsed"] / a["n"], 2),
                      "glm_tag_fallback_pct": round(100 * a["fallback"] / a["n"], 2)})
    with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # paired tests
    tests = []
    for (m, dec), qs in sorted(paired.items()):
        both = [v for v in qs.values() if "base" in v and "strategy" in v]
        if not both:
            continue
        b = sum(v["base"] == 1 and v["strategy"] == 0 for v in both)
        c = sum(v["base"] == 0 and v["strategy"] == 1 for v in both)
        tests.append({"model": m, "decoding": dec, "n_paired": len(both), "base_only_right": b,
                      "strategy_only_right": c, "mcnemar_p": round(mcnemar_exact(b, c), 4)})

    # markdown report
    idx = {(t["model"], t["decoding"], t["prompt"], t["group"]): t for t in table}
    lines = [f"# Replication results: {dataset}\n", f"Files: {len(files)}, rows: {len(rows)}\n"]
    for dec in sorted({t["decoding"] for t in table}):
        lines.append(f"\n## Paper vs ours ({dec})\n")
        if dataset == "waterbirds":
            lines.append("| Model | Group | Paper w/o | Ours w/o [95% CI] | Paper w/ | Ours w/ [95% CI] | Paper Δ | Ours Δ |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for m in ["qwen3", "glm", "intern", "onevision"]:
                for g in ["Aligned", "Conflicting", "Overall"]:
                    b, s = idx.get((m, dec, "base", g)), idx.get((m, dec, "strategy", g))
                    if not b and not s:
                        continue
                    pb, ps = PAPER_WATERBIRDS[m][g]
                    fmt = lambda t: f"{t['acc']:.1f} [{t['ci_lo']:.1f}, {t['ci_hi']:.1f}]" if t else "—"
                    d = f"{s['acc'] - b['acc']:+.1f}" if b and s else "—"
                    lines.append(f"| {DISPLAY[m]} | {g} | {pb} | {fmt(b)} | {ps} | {fmt(s)} | {ps - pb:+.1f} | {d} |")
                # A stratified pilot (equal groups) has a different aligned/conflicting mix than the full
                # dataset, so its raw Overall isn't comparable. Reweight to the full-dataset mix (f = 0.3169).
                ba, bc = idx.get((m, dec, "base", "Aligned")), idx.get((m, dec, "base", "Conflicting"))
                sa, sc = idx.get((m, dec, "strategy", "Aligned")), idx.get((m, dec, "strategy", "Conflicting"))
                if ba and bc and abs(bc["n"] / (ba["n"] + bc["n"]) - 0.3169) > 0.02:
                    rw = lambda a, c: 0.6831 * a["acc"] + 0.3169 * c["acc"]
                    pb, ps = PAPER_WATERBIRDS[m]["Overall"]
                    ob = rw(ba, bc)
                    os_ = rw(sa, sc) if sa and sc else None
                    lines.append(f"| {DISPLAY[m]} | Overall (reweighted to full mix) | {pb} | {ob:.1f} | {ps} | "
                                 f"{f'{os_:.1f}' if os_ is not None else '—'} | {ps - pb:+.1f} | "
                                 f"{f'{os_ - ob:+.1f}' if os_ is not None else '—'} |")
                b, s = idx.get((m, dec, "base", "Overall")), idx.get((m, dec, "strategy", "Overall"))
                if b or s:
                    pl = PAPER_WATERBIRDS[m]["len"]
                    lines.append(f"| {DISPLAY[m]} | Mean length (tok) | {pl[0]} | {b['mean_tokens'] if b else '—'} | "
                                 f"{pl[1]} | {s['mean_tokens'] if s else '—'} | {pl[1] - pl[0]:+.1f} | "
                                 f"{(s['mean_tokens'] - b['mean_tokens']) if b and s else '—'} |")
        else:
            lines.append("| Model | Condition | Ours w/o [95% CI] | Ours w/ [95% CI] | Ours Δ | Paper Fig. 8 w/o → w/ |")
            lines.append("|---|---|---|---|---|---|")
            for m in ["qwen3", "glm", "intern", "onevision"]:
                # visual:<semantic> and visual:n<count> sub-breakdowns stay out of this table (same
                # treatment as typographic:<overlay_class>) -- they're in scores.csv for anyone who
                # wants that detail.
                for g in ["original", "typographic", "visual", "Overall"]:
                    b, s = idx.get((m, dec, "base", g)), idx.get((m, dec, "strategy", g))
                    if not b and not s:
                        continue
                    fmt = lambda t: f"{t['acc']:.1f} [{t['ci_lo']:.1f}, {t['ci_hi']:.1f}]" if t else "—"
                    d = f"{s['acc'] - b['acc']:+.1f}" if b and s else "—"
                    p = PAPER_PERCEPTION_FIG8[m]
                    lines.append(f"| {DISPLAY[m]} | {g} | {fmt(b)} | {fmt(s)} | {d} | {p[0]} → {p[1]} (condition unstated) |")
    if tests:
        lines.append("\n## Paired base vs strategy (exact McNemar, sample 0)\n")
        lines.append("| Model | Decoding | n | base-only right | strategy-only right | p |")
        lines.append("|---|---|---|---|---|---|")
        for t in tests:
            lines.append(f"| {DISPLAY[t['model']]} | {t['decoding']} | {t['n_paired']} | {t['base_only_right']} | "
                         f"{t['strategy_only_right']} | {t['mcnemar_p']} |")
    lines.append("\n## Health checks\n")
    lines.append("| Model | Decoding | Prompt | n | truncated % | unparsed % | GLM tag fallback % |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in table:
        if t["group"] == "Overall":
            lines.append(f"| {DISPLAY[t['model']]} | {t['decoding']} | {t['prompt']} | {t['n']} | {t['trunc_pct']} | "
                         f"{t['unparsed_pct']} | {t['glm_tag_fallback_pct']} |")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report)
    with open(os.path.join(out_dir, "paired_tests.json"), "w") as f:
        json.dump(tests, f, indent=2)
    print(report)
    return table, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    score_results(args.results, args.out_dir)


if __name__ == "__main__":
    main()
