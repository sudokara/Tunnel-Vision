import os
from collections import defaultdict
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

PROJECT = Path(os.environ.get("TUNNEL_VISION_PROJECT", Path(__file__).resolve().parents[2]))
RUN = PROJECT / "outputs/document_guided_evaluation"
OUT = RUN / "document_guided_prompt_results.png"

def records(name):
    with (RUN / name).open() as file:
        return [json.loads(line) for line in file if line.strip()]

manifest = {row["example_id"]: row for row in records("manifest.jsonl")}
metrics = {row["example_id"]: row for row in records("response_metrics.jsonl")}
judgments = {row["example_id"]: row for row in records("judgments.jsonl")}
assert manifest.keys() == metrics.keys() and len(manifest) == 1152 and len(judgments) == 1107

primary = {"Clean": [], "Noisy average": []}
matched = defaultdict(dict)
for eid, judge in judgments.items():
    info = manifest[eid]
    metric = metrics[eid]
    doc = tuple(info["source_document_keys"])
    label = "Clean" if info["variant_id"] == "clean" else "Noisy average"
    primary[label].append((doc, [judge["correct"], judge["completeness"], metric["evidence_f1"]]))
    if info["num_distractors"] == 2 and info["distractor_type"] in ("random", "nearby"):
        key = (info["question_id"], info["gold_position"])
        matched[key][info["distractor_type"]] = (doc, metric["evidence_f1"])
assert [len(v) for v in primary.values()] == [123, 984]
pairs = [values for values in matched.values() if set(values) == {"random", "nearby"}]
assert pairs and all(row["random"][0] == row["nearby"][0] for row in pairs)
distractors = [(r["random"][0], [r["random"][1], r["nearby"][1]]) for r in pairs]

def summarize(rows):
    groups = defaultdict(list)
    for doc, values in rows:
        groups[doc].append(values)
    sums = np.array([np.sum(groups[d], axis=0) for d in sorted(groups)])
    sizes = np.array([len(groups[d]) for d in sorted(groups)])
    samples = np.random.default_rng(42).integers(0, len(sizes), size=(10000, len(sizes)))
    draws = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)[:, None]
    mean = 100 * sums.sum(axis=0) / sizes.sum()
    ci = 100 * np.quantile(draws, [.025, .975], axis=0)
    return mean, ci, draws

def distances(mean, ci):
    return np.maximum(0, np.stack((mean-ci[0], ci[1]-mean)))

ink, teal, gold, grid = "#15273a", "#28776a", "#d39a4d", "#e2e7ec"
plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":11, "text.color":ink,
    "axes.labelcolor":ink, "axes.titlecolor":ink, "axes.edgecolor":ink,
    "xtick.color":ink, "ytick.color":ink, "axes.spines.top":False,
    "axes.spines.right":False, "axes.linewidth":.8,
    "figure.facecolor":"white", "axes.facecolor":"white",
})
fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios":[1.55, 1]})
fig.subplots_adjust(left=.077, right=.98, bottom=.19, top=.73, wspace=.30)
fig.suptitle("Document-guided prompting on UniDoc-Bench", x=.077, y=.966,
             ha="left", fontsize=22, fontweight="bold")
fig.text(.077, .858, "Frozen Qwen3-VL-8B-Thinking  ·  128 questions", fontsize=12, color="#526274")
for ax in (left,right):
    ax.set_ylim(0,106)
    ax.set_yticks([0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.yaxis.grid(True,color=grid,linewidth=.75)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3.5)
error = {"ecolor":ink,"elinewidth":1.15,"capsize":3.4,"capthick":1.15}

labels = ["Correctness", "Completeness", "Evidence F1"]
x = np.arange(len(labels))
stats = {}
for index, ((label, rows), color) in enumerate(zip(primary.items(), [teal,gold], strict=True)):
    scores, ci, _ = summarize(rows)
    stats[label] = scores.tolist()
    at = x + (index-.5)*.39
    left.bar(at,scores,.34,color=color,label=label,yerr=distances(scores,ci),error_kw=error,zorder=3)
    for xi, v, high in zip(at,scores,ci[1],strict=True):
        left.text(xi,high+2.8,f"{v:.1f}",va="bottom",ha="center",fontsize=10.3,fontweight="bold")
left.set_xticks(x,labels)
left.set_xlim(-.58,2.58)
left.set_ylabel("Score")
left.set_title("Clean and noisy inputs",fontsize=14,pad=11)
left.legend(loc="lower center",bbox_to_anchor=(.50,-.30),ncol=2,frameon=False,
            fontsize=10.3,handlelength=1.40,columnspacing=1.50)

scores, ci, draws = summarize(distractors)
right.bar([0,1],scores,.53,color=[teal,gold],yerr=distances(scores,ci),error_kw=error,zorder=3)
for xi, v, high in zip([0,1],scores,ci[1],strict=True):
    right.text(xi,high+2.8,f"{v:.1f}",va="bottom",ha="center",fontsize=10.3,fontweight="bold")
right.set_xticks([0,1],["Random pages","Nearby pages"])
right.set_xlim(-.49,1.49)
right.set_title("Evidence F1 with two added pages",fontsize=14,pad=11)
right.set_xlabel("Matched question and gold-page position",fontsize=10.3,color="#526274",labelpad=10)

fig.savefig(OUT,dpi=300)
plt.close(fig)
delta_ci = 100 * np.quantile(draws[:,1]-draws[:,0], [.025,.975])
print(json.dumps({"scores":stats, "matched_layouts":len(pairs), "random_nearby_f1":scores.tolist(),
                  "paired_nearby_minus_random_ci":delta_ci.tolist()}))
