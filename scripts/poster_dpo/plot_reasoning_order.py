"""Update the poster's reasoning-length and page-order figures."""
import os
from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

PROJECT = Path(os.environ.get("TUNNEL_VISION_PROJECT", Path(__file__).resolve().parents[2]))
RUN = PROJECT / "outputs/modal_dpo_test32_judged/dpo"
OUT = PROJECT / "outputs/poster_dpo"
DL = Path(os.environ.get("TUNNEL_VISION_INPUTS", Path.home() / "Downloads"))
MODELS = ("Frozen base", "Clean SFT", "Distractor SFT", "DPO")
COLORS = dict(zip(MODELS, ("#28658f", "#d87a25", "#23863d", "#7652ab")))
STATUS_LABELS = ("Always correct", "Always wrong", "Changes")
STATUS_COLORS = ("#28756a", "#ad5663", "#e0ac55")
INK = "#17283b"
GRID = "#e4e8ec"

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

manifest = {row["example_id"]:row for row in read(RUN / "manifest.jsonl")}
metric_paths = [
    DL/"response_metrics.jsonl", DL/"response_metrics (1).jsonl",
    DL/"response_metrics (2).jsonl", RUN/"adjudicated/response_metrics.jsonl",
]
answer_paths = [
    DL/"predictions (1).jsonl", DL/"predictions.jsonl", DL/"predictions (2).jsonl",
    RUN/"predictions.jsonl",
]

def index(path):
    raw = read(path)
    records = {r["example_id"]:r for r in raw}
    assert len(raw) == len(records) == 288
    assert records.keys() == manifest.keys(), path
    assert all(r["sample_id"] == 0 and r["status"] == "ok" for r in raw), path
    return records

metrics = {model:index(path) for model,path in zip(MODELS,metric_paths,strict=True)}
answers = {model:index(path) for model,path in zip(MODELS,answer_paths,strict=True)}

clean = [eid for eid,r in manifest.items() if r["variant_id"]=="clean"]
available = [eid for eid in manifest if all(
    model[eid]["reasoning_tokens"] is not None for model in metrics.values()
)]
noisy = [eid for eid in available if manifest[eid]["num_distractors"]>0]
assert len(clean) == 32 and all(eid in available for eid in clean)
assert len(noisy) == 249

def reasoning_mean(model, ids):
    by_question = defaultdict(list)
    documents = {}
    for eid in ids:
        q = manifest[eid]
        qid = q["question_id"]
        by_question[qid].append(metrics[model][eid]["reasoning_tokens"])
        documents[qid] = tuple(q["source_document_keys"])
    assert len(by_question) == len(set(documents.values())) == 32
    points = np.array([np.mean(by_question[q]) for q in sorted(by_question)])
    rng = np.random.default_rng(42)
    replicates = rng.choice(points,size=(10000,len(points)),replace=True).mean(axis=1)
    return float(points.mean()), tuple(float(x) for x in np.percentile(replicates,[2.5,97.5]))

reasoning = {model:[reasoning_mean(model,ids) for ids in (clean,noisy)] for model in MODELS}
assert 980 < reasoning["Frozen base"][0][0] < 1020
assert 830 < reasoning["Frozen base"][1][0] < 870

# Baseline correctness counts reconstructed from the labeled percentages in the
# reference plot. The raw baseline run downloads contain citation data only.
correctness_counts = {
    "Random": {
        "Frozen base": [10,18,4], "Clean SFT": [10,16,6], "Distractor SFT": [9,16,7],
    },
    "Nearby": {
        "Frozen base": [10,16,6], "Clean SFT": [9,18,5], "Distractor SFT": [8,14,10],
    },
}
expected_citation_counts = {"Random":[6,15,2],"Nearby":[12,10,19]}
citations = {}
for kind in ("Random","Nearby"):
    groups = defaultdict(list)
    for eid,r in manifest.items():
        if r["distractor_type"] == kind.lower() and r["num_distractors"] == 2:
            groups[r["question_id"]].append(eid)
    assert len(groups) == 32
    assert len({tuple(manifest[v[0]]["source_document_keys"]) for v in groups.values()}) == 32
    for group in groups.values():
        assert {manifest[eid]["gold_position"] for eid in group} == {"beginning","middle","end"}
        assert len(group) == 3
        assert len({frozenset(manifest[eid]["context_page_ids"]) for eid in group}) == 1
    correct_per_question = [sum(metrics["DPO"][eid]["correctness"] for eid in ids) for ids in groups.values()]
    correctness_counts[kind]["DPO"] = [
        sum(v==3 for v in correct_per_question),
        sum(v==0 for v in correct_per_question),
        sum(0<v<3 for v in correct_per_question),
    ]
    citations[kind] = [
        sum(len({frozenset(answers[model][eid]["predicted_page_ids"]) for eid in ids})>1
            for ids in groups.values())
        for model in MODELS
    ]
    assert citations[kind][:3] == expected_citation_counts[kind]

def citation_ci(k):
    # With exactly one binary observation per document, the resampled count is
    # exactly binomial. This avoids Monte Carlo noise in the percentile limits.
    p = Fraction(k,32)
    cdf = Fraction()
    bounds = []
    thresholds = [Fraction(1,40),Fraction(39,40)]
    for x in range(33):
        cdf += comb(32,x)*p**x*(1-p)**(32-x)
        while len(bounds) < 2 and cdf >= thresholds[len(bounds)]:
            bounds.append(100*x/32)
    return bounds

plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":12, "text.color":INK,
    "axes.labelcolor":INK, "axes.titlecolor":INK, "axes.edgecolor":INK,
    "xtick.color":INK, "ytick.color":INK, "axes.spines.top":False,
    "axes.spines.right":False, "axes.linewidth":.85,
    "figure.facecolor":"white","axes.facecolor":"white",
})

def error_distances(points, intervals):
    low,high = np.asarray(intervals).T
    y = np.asarray(points)
    assert np.all(y>=low) and np.all(y<=high)
    return np.array([y-low,high-y])

OUT.mkdir(parents=True,exist_ok=True)
fig,ax = plt.subplots(figsize=(6.65,5.05))
fig.subplots_adjust(left=.157,right=.98,bottom=.125,top=.79)
ax.set_title("Mean reasoning length",fontsize=17,pad=10)
ax.set_ylabel("Reasoning tokens")
ax.set_xticks([0,1],["Clean","Noisy average"])
ax.set_xlim(-.55,1.55)
ax.set_ylim(0,1470)
ax.set_yticks(np.arange(0,1401,200))
ax.yaxis.grid(True,color=GRID,linewidth=.75)
ax.set_axisbelow(True)
for i,(model,values) in enumerate(reasoning.items()):
    counts,intervals = zip(*values)
    x = np.arange(2)+(i-1.5)*.207
    ax.bar(x,counts,.19,color=COLORS[model],yerr=error_distances(counts,intervals),
           error_kw={"ecolor":INK,"elinewidth":1.2,"capsize":3.5,"capthick":1.15},
           zorder=3)
fig.legend([Patch(facecolor=COLORS[n]) for n in MODELS],MODELS,loc="upper center",
           bbox_to_anchor=(.526,.988),ncol=2,frameon=False,fontsize=11.2,
           columnspacing=1.6,handlelength=1.6)
fig.savefig(OUT/"reasoning_length_dpo.png",dpi=300)
plt.close(fig)

fig,axes = plt.subplots(2,2,figsize=(12.9,7.5))
fig.subplots_adjust(left=.12,right=.977,bottom=.105,top=.82,hspace=.53,wspace=.235)
fig.suptitle("Aggregate scores can hide sensitivity to page order",fontsize=18,y=.975)
fig.legend([Patch(facecolor=c) for c in STATUS_COLORS],STATUS_LABELS,
           loc="upper center",bbox_to_anchor=(.5,.932),ncol=3,
           frameon=False,fontsize=11.6)
for i,kind in enumerate(("Random","Nearby")):
    left,right=axes[i]
    left.set_title(f"{kind}: correctness across all three orders",fontsize=14,pad=11)
    right.set_title(f"{kind}: cited page set changes",fontsize=14,pad=11)
    for y,model in enumerate(MODELS):
        counts=correctness_counts[kind][model]
        assert sum(counts) == 32
        offset=0
        for k,count in enumerate(counts):
            width=100*count/32
            left.barh(y,width,left=offset,height=.76,color=STATUS_COLORS[k])
            if width>=8.5:
                left.text(offset+width/2,y,f"{width:.1f}%",ha="center",va="center",
                          color="white" if k<2 else INK,fontsize=10.7)
            offset+=width
    left.set_yticks(range(4),MODELS)
    left.tick_params(axis="y",length=0,pad=7)
    left.set_xlim(0,100)
    left.set_ylim(3.55,-.55)
    left.set_xticks([0,20,40,60,80,100])
    left.set_xlabel("Questions (%)",labelpad=6)

    counts=citations[kind]
    points=np.array(counts)*100/32
    limits=[citation_ci(k) for k in counts]
    right.bar(np.arange(4),points,.62,color=[COLORS[m] for m in MODELS],
              yerr=error_distances(points,limits),
              error_kw={"ecolor":INK,"elinewidth":1.2,"capsize":4,"capthick":1.1},zorder=3)
    for x,((_,hi),k) in enumerate(zip(limits,counts,strict=True)):
        right.text(x,hi+2.3,f"{k}/32",ha="center",va="bottom",fontsize=10.6)
    right.set_xticks(range(4),MODELS)
    right.set_ylabel("Questions (%)")
    right.set_xlim(-.5,3.5)
    right.set_ylim(0,112)
    right.set_yticks([0,20,40,60,80,100])
    right.yaxis.grid(True,color=GRID,linewidth=.75)
    right.set_axisbelow(True)
fig.savefig(OUT/"page_order_sensitivity_dpo.png",dpi=300)
plt.close(fig)

print(json.dumps({
    "reasoning_clean_noisy":reasoning,"correctness_stability_counts":correctness_counts,
    "citation_change_counts":citations,"DPO_citation_change_ci":{k:citation_ci(v[-1]) for k,v in citations.items()},
},indent=2))
