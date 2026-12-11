import argparse
import json,collections,statistics,random,csv,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
parser = argparse.ArgumentParser(description="Recreate the noisy pilot figures from saved judgments.")
parser.add_argument("results_dir", type=Path)
D = parser.parse_args().results_dir
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []
raw=read(D/'results.jsonl'); refs=read(D/'reference_judgments.jsonl');visual=read(D/'visual_judgments.jsonl')
ref={r['question_id']:r for r in refs};vis={r['question_id']:r for r in visual}
rows=[]
for r in raw:
 if r.get('status')!='ok':continue
 q=r['question_id'];a=ref.get(q);v=vis.get(q); gold=set(r['gold_labels']);pred=set(r['predicted_page_ids']);present=set(r['labels']);
 doc='/'.join(r['gold_page_paths'][0].split('/')[1:3]);
 rows.append({'question_id':q,'domain':r['domain'],'answer_type':r['answer_type'],'doc':doc,'question':r['question'],'reference':r['reference'],'answer':r['answer'],'input_tokens':r.get('input_tokens'),'reasoning_tokens':r.get('reasoning_tokens'),'seconds':r.get('seconds'),'citation_exact':int(pred==gold),'citation_precision':len(pred&gold)/len(pred) if pred else 0,'citation_recall':len(pred&gold)/len(gold) if gold else None,'cites_distractor':int(bool(pred&(present-gold))),'correctness':int(a['correct']) if a and not a['needs_review'] else None,'completeness':a['completeness'] if a and not a['needs_review'] else None,'reference_review':a['needs_review'] if a else None,'faithfulness':v['faithfulness'] if v and not v['needs_review'] else None,'visual_review':v['needs_review'] if v else None,'visual_claims':len(v['claims']) if v else None,'gold_pages':json.dumps(r['gold_page_paths']),'reference_judgment':json.dumps(a,ensure_ascii=False) if a else '', 'visual_judgment':json.dumps(v,ensure_ascii=False) if v else ''})
with (D/'response_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cols=['#2878d0','#ef6733','#5aa66d'];plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
# Resample source documents within each group, averaging questions within the resampled pool.
def summarize(rows,key):
 r=[x for x in rows if x.get(key) is not None]
 if not r:return None
 vals=[float(x[key]) for x in r];mean=statistics.mean(vals);g=collections.defaultdict(list)
 for x in r:g[x['doc']].append(float(x[key]))
 docs=list(g);rng=random.Random(9821);samples=[]
 for _ in range(2000):
  draw=[rng.choice(docs) for _ in docs];a=[v for d in draw for v in g[d]];samples.append(statistics.mean(a))
 samples.sort();return mean,samples[int(.025*len(samples))],samples[int(.975*len(samples))],len(r),len(docs)
def bar_figure(groups,metric_specs,title,ylabel,name,percent=True):
 fig,ax=plt.subplots(figsize=(8.7,4.8));width=.76/len(metric_specs);positions=list(range(len(groups)))
 for j,(key,label,color) in enumerate(metric_specs):
  for i,(group, subset) in enumerate(groups):
   stat=summarize(subset,key)
   if not stat:continue
   mean,lo,hi,n,nd=stat;mult=100 if percent else 1;x=i+(j-(len(metric_specs)-1)/2)*width
   ax.bar(x,mean*mult,width*.95,color=color,label=label if i==0 else None,zorder=3)
   ax.errorbar(x,mean*mult,yerr=[[max(0,mean-lo)*mult],[max(0,hi-mean)*mult]],fmt='none',ecolor='black',capsize=3,lw=1,zorder=4)
   ax.text(x,hi*mult+(1.4 if percent else max(8,hi*.015)),(f'{mean*mult:.1f}' if percent else f'{mean*mult:.0f}')+f'\n(n={n})',ha='center',va='bottom',fontsize=7)
 ax.set_xticks(positions,[g for g,_ in groups]);ax.set_ylabel(ylabel);ax.set_title(title+'\nQwen3-VL-8B-Thinking · random + nearby')
 ax.grid(axis='y',color='#dedede',linewidth=.7,zorder=0);ax.set_axisbelow(True)
 if percent:ax.set_ylim(0,120)
 else:ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.1)
 if len(metric_specs)>1:ax.legend(frameon=False,ncol=len(metric_specs),loc='upper center',bbox_to_anchor=(.5,-.13))
 fig.text(.5,.005,'Metric n excludes unscored/review cases. Whiskers: 95% source-document bootstrap CI.',ha='center',fontsize=8,color='#555')
 fig.tight_layout(rect=(0,.05,1,1));fig.savefig(D/name,dpi=240,bbox_inches='tight');fig.savefig((D/name).with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
mods=[('Image only','image_only'),('Text only','text_only'),('Image + text','image_plus_text_as_answer'),('Table required','table_required')]
groups=[(label,[x for x in rows if x['answer_type']==code]) for label,code in mods]+[('Overall',rows)]
bar_figure(groups,[('correctness','Correctness',cols[0]),('completeness','Completeness',cols[1])],'UniDoc noisy baseline — answer quality','judge score (%)','answer_quality_by_type.png')
bar_figure(groups,[('faithfulness','Visual faithfulness',cols[2])],'UniDoc noisy baseline — visual faithfulness','mean supported claims per answer (%)','faithfulness_by_type.png')
bar_figure(groups,[('reasoning_tokens','Reasoning length',cols[0])],'UniDoc noisy baseline — reasoning length','mean reasoning length (tokens)','reasoning_length_by_type.png',False)
bar_figure(groups,[('citation_precision','Citation precision',cols[0]),('citation_recall','Citation recall',cols[1])],'UniDoc noisy baseline — citation overlap','gold page overlap (%)','citation_overlap_by_type.png')
ranked=sorted([x for x in rows if x['reasoning_tokens'] is not None],key=lambda x:x['reasoning_tokens']);bins=[]
for i in range(4):
 chunk=ranked[len(ranked)*i//4:len(ranked)*(i+1)//4]
 if chunk:bins.append((f"Q{i+1}\n{chunk[0]['reasoning_tokens']}–{chunk[-1]['reasoning_tokens']}\n(n={len(chunk)})",chunk))
fig,ax=plt.subplots(figsize=(7,4.6))
points=[]
for label,chunk in bins:
 stat=summarize(chunk,'correctness')
 if stat:
  y,lo,hi,n,nd=stat; x=statistics.mean(r['reasoning_tokens'] for r in chunk if r['correctness'] is not None)
  points.append((x,y,lo,hi,n))
if points:
 ax.errorbar([x[0] for x in points],[100*x[1] for x in points],yerr=[[100*(x[1]-x[2]) for x in points],[100*(x[3]-x[1]) for x in points]],color=cols[0],marker='o',capsize=3,lw=1.3)
 for x,y,lo,hi,n in points:ax.annotate(f'n={n}',(x,100*y),xytext=(4,6),textcoords='offset points',fontsize=8)
ax.set(xlabel='mean reasoning length per quartile (tokens)',ylabel='judge correctness (%)',ylim=(0,105),title='UniDoc noisy baseline — correctness vs. reasoning length\nQwen3-VL-8B-Thinking · random + nearby')
ax.grid(color='#dedede',linewidth=.7);ax.set_axisbelow(True)
fig.text(.5,.01,'Descriptive association, not a test-time compute intervention. Whiskers: 95% document bootstrap CI.',ha='center',fontsize=8,color='#555')
fig.tight_layout(rect=(0,.05,1,1));fig.savefig(D/'accuracy_by_reasoning_bin.png',dpi=240,bbox_inches='tight');fig.savefig(D/'accuracy_by_reasoning_bin.pdf',bbox_inches='tight');plt.close(fig)
summary={'responses':len(rows),'reference_judgments':len(ref),'reference_needs_review':sum(x.get('reference_review') is True for x in rows),'visual_judgments':len(vis),'visual_needs_review':sum(x.get('visual_review') is True for x in rows),'metrics':{k:summarize(rows,k) for k in ['correctness','completeness','faithfulness','citation_exact','citation_precision','citation_recall','cites_distractor','reasoning_tokens','seconds']},'domains':dict(collections.Counter(x['domain'] for x in rows)),'answer_types':dict(collections.Counter(x['answer_type'] for x in rows))}
(D/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
