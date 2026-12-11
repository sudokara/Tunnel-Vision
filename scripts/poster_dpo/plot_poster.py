"""Recreate poster plot groups with the source-reviewed DPO results."""
import os
from collections import defaultdict
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pdfplumber

PROJECT = Path(os.environ.get("TUNNEL_VISION_PROJECT", Path(__file__).resolve().parents[2]))
OUT = PROJECT / "outputs/poster_dpo"
RUN = PROJECT / "outputs/modal_dpo_test32_judged/dpo"
DOWNLOADS = Path(os.environ.get("TUNNEL_VISION_INPUTS", Path.home() / "Downloads"))
POSTER = DOWNLOADS / "poster_pages.pdf"
NAMES = ("Clean SFT", "Distractor SFT", "DPO")
COLORS = {"Clean SFT": "#d87a25", "Distractor SFT": "#23863d", "DPO": "#7652ab"}
MARKERS = {"Clean SFT": "o", "Distractor SFT": "s", "DPO": "D"}
INK = "#17283b"
SECONDARY = "#546375"
JOINT_COLORS = ["#78b8a1", "#28756a", "#dc9a60", "#a54651"]
JOINT_LABELS = [
    "Correct, added page cited", "Correct, no added page cited",
    "Wrong, gold page cited", "Wrong, no gold page cited",
]

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

manifest = {r["example_id"]: r for r in rows(RUN / "manifest.jsonl")}
model_paths = {
    "Clean SFT": DOWNLOADS / "response_metrics (1).jsonl",
    "Distractor SFT": DOWNLOADS / "response_metrics (2).jsonl",
    "DPO": RUN / "adjudicated/response_metrics.jsonl",
}
models = {}
for model, path in model_paths.items():
    original = rows(path)
    assert len(original) == len(manifest) == 288
    assert {r["example_id"] for r in original} == set(manifest)
    models[model] = [
        {**manifest[r["example_id"]], **r}
        for r in original
    ]

def subset(model, variants=None, *, noisy=False):
    return [
        r for r in models[model]
        if (variants is None or r["variant_id"] in variants)
        and (not noisy or r["num_distractors"] > 0)
    ]

def report(rows, metric, *, ci=False):
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[tuple(row["source_document_keys"])].append(row[metric])
    assert len(by_doc) == 32 and len({len(values) for values in by_doc.values()}) == 1
    values = np.array([np.mean(by_doc[key]) for key in sorted(by_doc)]) * 100
    point = float(values.mean())
    if not ci:
        return point
    draws = np.random.default_rng(42).choice(values, size=(10000, 32)).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return point, (float(low), float(high))

def rgb_match(rgb, hex_color):
    return isinstance(rgb, tuple) and all(
        abs(a-b) < 1e-7 for a, b in zip(rgb, matplotlib.colors.to_rgb(hex_color))
    )

def grid_scale(page, left, right):
    grid = sorted(
        line["y0"] for line in page.lines
        if abs(line["x0"]-left) < .01 and abs(line["x1"]-right) < .01
        and isinstance(line["stroking_color"], float)
        and abs(line["stroking_color"]-.6901960784) < 0.0001
    )
    assert len(grid) == 5
    return grid[0], (grid[-1]-grid[0])/100

def intervals_on_pdf(page, axes, color, *, xs=None):
    left, right = axes
    zero, scale = grid_scale(page, left, right)
    lines = [
        line for line in page.lines
        if left < line["x0"] < right and line["x0"] == line["x1"]
        and line["y1"] > line["y0"] and rgb_match(line["stroking_color"], color)
    ]
    if xs is not None:
        lines = [line for line in lines if min(abs(line["x0"]-x) for x in xs) < .06]
    return [
        tuple((line[coord]-zero)/scale for coord in ("y0", "y1"))
        for line in sorted(lines, key=lambda l: l["x0"])
    ]

def center_points_on_pdf(page, axes, x_centers, marker_shape):
    zero, scale = grid_scale(page, *axes)
    things = page.curves if marker_shape == "o" else page.rects
    markers = []
    for x in x_centers:
        match = [
            shape for shape in things
            if abs((shape["x0"]+shape["x1"])/2-x) < .035
            and abs((shape["x1"]-shape["x0"])-6) < .025
            and abs((shape["y1"]-shape["y0"])-6) < .025
        ]
        assert len(match) == 1, (marker_shape,x,match)
        y = (match[0]["y0"]+match[0]["y1"])/2
        markers.append((y-zero)/scale)
    return markers

def citation_points_on_pdf(page, axes, color):
    zero, scale = grid_scale(page, *axes)
    rects = sorted(
        (r for r in page.rects if axes[0] < r["x0"] < axes[1]
         and abs(r["y0"]-zero) < .01 and rgb_match(r["non_stroking_color"],color)),
        key=lambda r:r["x0"],
    )
    assert len(rects) == 4
    return ([(rect["y1"]-zero)/scale for rect in rects],
            [(rect["x0"]+rect["x1"])/2 for rect in rects])

def stacks_on_pdf(page):
    rects = [r for r in page.rects if 506.87 < r["x0"] < 752.4 and
             any(rgb_match(r["non_stroking_color"],c) for c in JOINT_COLORS) and r["height"] > 80]
    top_to_bottom = sorted({r["y0"] for r in rects},reverse=True)
    result = {}
    for model,y in zip(NAMES[:2],top_to_bottom,strict=True):
        items = sorted((r for r in rects if r["y0"]==y), key=lambda r:r["x0"])
        counts = [round(r["width"] / 245.52 * 256) for r in items]
        assert len(counts) == 4 and sum(counts) == 256
        result[model] = [100*n/256 for n in counts]
    return result

def dpo_stacks():
    source = subset("DPO",noisy=True)
    assert len(source) == 256
    groups = [
        sum(r["correctness"] == 1 and r["distractor_cited"] == 1 for r in source),
        sum(r["correctness"] == 1 and r["distractor_cited"] == 0 for r in source),
        sum(r["correctness"] == 0 and r["evidence_recall"] > 0 for r in source),
        sum(r["correctness"] == 0 and r["evidence_recall"] == 0 for r in source),
    ]
    assert sum(groups) == 256 and sum(groups[:2]) == 99
    return [100*n/256 for n in groups]

AXES5 = [(67.32, 265.32), (320.76, 518.76), (574.2, 772.2)]
AXES6 = (63.36, 372.24)
POSITION = ("beginning","middle","end")
SLIDE5 = [
    [("clean",), *[(f"random_{n}_beginning",) for n in (1,2,4)]],
    [tuple(f"{t}_2_{pos}" for pos in POSITION) for t in ("random","nearby")],
    [(f"nearby_2_{pos}",) for pos in POSITION],
]
METRICS6 = ("evidence_precision","evidence_recall","evidence_exact","distractor_cited")

line_groups = []
citation_data = {}
with pdfplumber.open(POSTER) as pdf:
    for i, (axes, panel) in enumerate(zip(AXES5, SLIDE5, strict=True)):
        metric = "correctness" if i == 0 else "evidence_f1"
        values = {}
        for model in NAMES:
            if model == "DPO":
                vals = [report(subset(model,v),metric,ci=True) for v in panel]
                values[model] = ([v[0] for v in vals], [v[1] for v in vals])
                continue
            caps = intervals_on_pdf(pdf.pages[4],axes,COLORS[model])
            assert len(caps)==len(panel)
            if i == 0:
                xs = [77.84,121.32,164.80,251.75] if model=="Clean SFT" else [80.89,124.36,167.84,254.8]
                centers = center_points_on_pdf(pdf.pages[4],axes,xs,MARKERS[model])
                points = [round(x*32/100)*100/32 for x in centers]
                assert all(abs(a-b) < .025 for a,b in zip(points,centers))
            else:
                points = [report(subset(model,v),metric) for v in panel]
            values[model] = (points,caps)
        line_groups.append(values)

    for model in NAMES:
        source = subset(model,noisy=True)
        if model == "DPO":
            values = [report(source,m,ci=True) for m in METRICS6]
            citation_data[model] = ([v[0] for v in values],[v[1] for v in values])
        else:
            centers,xs = citation_points_on_pdf(pdf.pages[5],AXES6,COLORS[model])
            points = [report(source,m) for m in METRICS6]
            assert all(abs(a-b) < .015 for a,b in zip(points,centers))
            intervals = intervals_on_pdf(pdf.pages[5],AXES6,INK,xs=xs)
            assert len(intervals) == 4
            citation_data[model] = (points,intervals)
    stacks = stacks_on_pdf(pdf.pages[5])
    stacks["DPO"] = dpo_stacks()

plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":12, "text.color":INK,
    "axes.labelcolor":INK, "axes.titlecolor":INK, "axes.edgecolor":"#202932",
    "xtick.color":INK, "ytick.color":INK,
    "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":.8,
    "figure.facecolor":"white", "axes.facecolor":"white",
})

def score_axis(ax):
    ax.set_ylim(0,106)
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis="y",color="#e1e6eb",linewidth=.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.5)

def asymmetric_yerr(points, limits):
    a = np.asarray(points)
    low,high = np.asarray(limits).T
    assert np.all(a>=low-1e-6) and np.all(a<=high+1e-6)
    return np.maximum(0, np.vstack((a-low,high-a)))

def add_line_panel(ax, values, x, labels, title, xlabel):
    for i,model in enumerate(NAMES):
        points,limits = values[model]
        ax.errorbar(
            np.asarray(x)+(i-1)*.067, points, yerr=asymmetric_yerr(points,limits),
            c=COLORS[model], marker=MARKERS[model], lw=1.9, ms=5.2,
            elinewidth=1.05, capsize=3, capthick=1.05, zorder=3+i,
        )
    ax.set_xticks(x,labels)
    ax.set_xlim(min(x)-.19,max(x)+.19)
    ax.set_title(title,fontsize=15,pad=11)
    ax.set_xlabel(xlabel,fontsize=11,color=SECONDARY,labelpad=10)
    score_axis(ax)

OUT.mkdir(parents=True,exist_ok=True)
f,axes = plt.subplots(1,3,figsize=(12.7,4.55))
f.subplots_adjust(left=.046,right=.984,bottom=.148,top=.76,wspace=.27)
f.legend(
    [Line2D([],[],marker=MARKERS[n],lw=2,c=COLORS[n],ms=5.7) for n in NAMES],
    NAMES,loc="upper center",bbox_to_anchor=(.5,.985),ncol=3,frameon=False,fontsize=12.4,
)
add_line_panel(axes[0],line_groups[0],[0,1,2,4],["0","1","2","4"],
               "Number of random pages\nCorrectness (%)","Gold evidence first")
add_line_panel(axes[1],line_groups[1],[0,1],["Random","Nearby"],
               "Distractor type\nEvidence F1 (%)","Two added pages, averaged across positions")
add_line_panel(axes[2],line_groups[2],[0,1,2],["First","Middle","Last"],
               "Gold-evidence position\nEvidence F1 (%)","Two nearby pages")
f.savefig(OUT/"slide_5_distractor_comparisons.png",dpi=300)
plt.close(f)

f,(left,right)=plt.subplots(1,2,figsize=(12.65,4.95),gridspec_kw={"width_ratios":[1.08,1]})
f.subplots_adjust(left=.072,right=.978,bottom=.255,top=.78,wspace=.45)
left.set_title("Citation precision and recall",fontsize=15,pad=13)
right.set_title("Answer / citation outcomes",fontsize=15,pad=13)
x=np.arange(4)
for i,model in enumerate(NAMES):
    points,limits = citation_data[model]
    left.bar(x+(i-1)*.249,points,.223,color=COLORS[model],yerr=asymmetric_yerr(points,limits),
             error_kw={"ecolor":INK,"elinewidth":1.02,"capsize":2.6,"capthick":1.02},zorder=3)
left.set_xticks(x,["Precision","Recall","Exact\nset","Any added\npage"])
left.set_ylabel("Score / responses (%)")
left.set_xlim(-.49,3.49)
score_axis(left)
f.legend([Patch(facecolor=COLORS[n]) for n in NAMES],NAMES,loc="upper center",
         bbox_to_anchor=(.5,.985),ncol=3,frameon=False,fontsize=12.4)

for y,model in enumerate(NAMES):
    offset=0
    for i,(value,color) in enumerate(zip(stacks[model],JOINT_COLORS,strict=True)):
        right.barh(y,value,left=offset,height=.59,color=color,zorder=2)
        if value >= 7:
            right.text(offset+value/2,y,f"{value:.1f}%",ha="center",va="center",
                       color="white" if i in (1,3) else INK,fontsize=8.5 if value < 9 else 10.6,zorder=3)
        offset+=value
right.set_xlim(0,100)
right.set_ylim(2.5,-.5)
right.set_yticks(range(3),NAMES)
right.set_xticks([0,50,100])
right.set_xlabel("Responses (%)",labelpad=5)
right.tick_params(length=3.5)
right.tick_params(axis="y",length=0,pad=7)
f.legend([Patch(facecolor=c) for c in JOINT_COLORS],JOINT_LABELS,loc="lower center",
         bbox_to_anchor=(.5,.027),ncol=2,frameon=False,fontsize=10.7,columnspacing=2)
f.savefig(OUT/"slide_6_citation_outcomes.png",dpi=300)
plt.close(f)

print(json.dumps({
    "slide5_dpo": [p["DPO"] for p in line_groups],
    "slide6_dpo_citations": citation_data["DPO"], "slide6_dpo_outcomes": stacks["DPO"],
},indent=2))
