#!/usr/bin/env python3
"""Plot matched clean and two-page-noisy results; no inference or judging."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CAPTION = ('Blue circles: standard clean; orange diamonds: Idis clean; purple triangles: two added pages. '
           'Correctness uses different judges and rubrics for clean and noisy runs. '
           'Bars show 95% document-bootstrap intervals.')


def read_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def estimate(rows, field, repetitions, seed):
    groups = {}
    for row in rows:
        groups.setdefault(row['source_document_ids'], []).append(float(row[field]))
    if len(groups) < 2:
        raise ValueError('Need at least two source documents for a bootstrap interval')
    values = [np.array(v) for v in groups.values()]
    sums = np.array([v.sum() for v in values]); sizes = np.array([len(v) for v in values])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(repetitions, len(values)))
    samples = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return {'mean': float(sums.sum()/sizes.sum()), 'ci': [float(x) for x in np.quantile(samples,[.025,.975])],
            'questions': int(sizes.sum()), 'documents': len(values)}


def render(paired_path, noisy_path, output, repetitions=5000, seed=42):
    clean = read_rows(paired_path); noisy = read_rows(noisy_path)
    def key(row): return (row['question_id'], row['sample_id'])
    assert len({key(r) for r in clean}) == len(clean)
    assert len({key(r) for r in noisy}) == len(noisy)
    by_key = {key(r):r for r in noisy}
    merged=[]
    for c in clean:
        if key(c) not in by_key: continue
        n=by_key[key(c)]
        assert c['source_document_ids'] == n['source_document_ids']
        assert n['added_page_count']=='2' and n['position'] in ('first','last')
        g=set(json.loads(n['gold_labels'])); p=set(json.loads(n['predicted_page_ids']))
        f=2*len(g&p)/(len(g)+len(p)) if len(g)+len(p) else 0
        assert abs(f-float(n['evidence_f1'])) < 1e-10
        merged.append({**c, 'position': n['position'], 'noisy_correctness':n['correctness'], 'noisy_evidence_f1':n['evidence_f1']})
    assert merged
    cohorts={'correctness':[r for r in merged if r['noisy_correctness'] in ('0','1','0.0','1.0')], 'evidence_f1':merged}
    for metric, rows in cohorts.items():
        if not rows: raise ValueError('No scored overlap for '+metric)
    stats={}
    for metric, rows in cohorts.items():
        stats[metric]={c:estimate(rows,c+'_'+metric,repetitions,seed) for c in ('base','idis','noisy')}
        for pos in ('first','last'):
            stats[metric][pos]=estimate([r for r in rows if r['position']==pos],'noisy_'+metric,repetitions,seed)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'semibold',
                         'axes.edgecolor':'#59616a','grid.color':'#e5e9ed','axes.axisbelow':True})
    fig, axes=plt.subplots(2,2,figsize=(10,6.7))
    styles={'base':('#28689b','o','white'),'idis':('#d17828','D','white'),'noisy':('#7652a0','^','#7652a0')}
    def point(ax,x,entry,kind):
        color,marker,face=styles[kind]; y=entry['mean']; lo,hi=entry['ci']
        # Quantile intervals can exclude the observed mean in very small samples.
        ax.plot([x,x],[lo,hi],color=color,lw=1.6); ax.plot([x-.04,x+.04],[lo,lo],color=color,lw=1.6); ax.plot([x-.04,x+.04],[hi,hi],color=color,lw=1.6)
        ax.plot(x,y,marker=marker,color=color,markerfacecolor=face,markeredgewidth=1.6,markersize=7,linestyle='none')
    for i,metric in enumerate(('correctness','evidence_f1')):
        for j in range(2):
            ax=axes[i,j]; ax.set_ylim(-.025,1.025); ax.set_yticks([0,.5,1]); ax.grid(axis='y')
            ax.set_ylabel('Correctness (different rubrics)' if i==0 else 'Evidence F1')
            if i==0: ax.set_title(('Added pages','Gold-page position')[j])
            if j==0:
                ax.set_xlim(-.25,4.15); ax.set_xticks([0,1,2,4]); ax.set_xlabel('Added pages')
                for c in ('base','idis'): point(ax,0,stats[metric][c],c)
                point(ax,2,stats[metric]['noisy'],'noisy')
            else:
                ax.set_xlim(-.5,2.5); ax.set_xticks([0,1,2],['Beginning','Middle','End']); ax.set_xlabel('Gold-page position')
                point(ax,0,stats[metric]['first'],'noisy'); point(ax,2,stats[metric]['last'],'noisy')
    fig.tight_layout(h_pad=2,w_pad=2); output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=260,bbox_inches='tight',facecolor='white'); plt.close(fig)
    summary={'matched_questions':len(merged),'bootstrap':{'unit':'source document','repetitions':repetitions,'seed':seed},
             'warning':'Clean and noisy correctness use different judges and rubrics; differences cannot be interpreted as a distractor effect.',
             'statistics':stats}
    output.with_name('robustness_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired-csv',type=Path,default=HERE/'paired_metrics.csv')
    p.add_argument('--noisy-csv',type=Path,default=HERE/'noisy_metrics.csv')
    p.add_argument('--output',type=Path,default=HERE/'robustness_partial.png')
    p.add_argument('--bootstrap',type=int,default=5000); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); print(json.dumps(render(a.paired_csv,a.noisy_csv,a.output,a.bootstrap,a.seed),indent=2))

if __name__=='__main__': main()
