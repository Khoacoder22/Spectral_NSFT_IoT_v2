import json, csv, math, sys
from pathlib import Path
from statistics import mean
g=Path(r'C:\Users\Admin\Documents\Codex\2026-12-05\https-github-com-khoacoder22-spectral-nsft\work\grouping')
here=Path(__file__).resolve().parent
dest=here.parent/'outputs'/'Table9'
dest.mkdir(parents=True,exist_ok=True)
data=json.loads((here/'data.json').read_text())
spec=[r for r in data['runs'] if r[1]=='Spectral NFST']
q=[2,3,2,2,3,5,2,2]
names=data['names']
mtd=['None','Random','k-means','MaxST']
def grab(f):return json.loads(f.read_text(encoding='utf-8-sig'))
out=[]
for i,row in enumerate(spec):
 j=i//3
 name,seed,ds,gamma,qs=row[0],row[2],row[8],row[12],row[13]
 assert name==names[j] and seed==42+i%3 and q[j]==qs
 p=g/(f'{ds}_{seed}'+('_q2g074' if j==7 else '')+'.json')
 z=grab(p)
 assert (z['seed'],z['dataset'],z['params']['gamma'],z['params']['kernel'],z['params']['n_components'])==(seed,ds,gamma,row[11],qs)
 assert abs(z['reference']-row[3])<1e-9
 none=here/f'{ds}_{seed}_none.json'
 ns=None
 if none.exists():
  f=grab(none)
  assert f['params']==dict(z['params'],n_components=1) and f['seed']==seed and f['dataset']==ds
  assert (f['train'],f['test'])==(z['ntrain'],z['ntest'])
  ns=f['macro_f1']
 fast=[ns]+[z['metrics'][m]['f1'] for m in mtd[1:]]
 match=abs(row[3]-fast[-1])<1e-9
 main=[*fast[:3],row[3]] if match else [None,None,None,row[3]]
 ref=here/f'{ds}_{seed}_full.json'
 if ref.exists():
  v=grab(ref)
  assert v['params']==z['params'] and v['seed']==seed and v['dataset']==ds
  assert abs(v['metrics']['MaxST']['f1']-row[3])<1e-9
  main=[v['metrics'][m]['f1'] for m in mtd[:3]]+[row[3]]
 elif not match and (g/f'{ds}_{seed}_ref.json').exists():
  ref=g/f'{ds}_{seed}_ref.json'
  v=grab(ref)
  assert v['params']==z['params'] and v['seed']==seed and v['dataset']==ds and abs(v['metrics']['MaxST']['f1']-row[3])<1e-9
  main[1:3]=[v['metrics'][m]['f1'] for m in mtd[1:3]]
 out.append(dict(name=name,ds=ds,seed=seed,q=qs,gamma=gamma,scaler=row[9],poly=row[10],kernel=row[11],ntrain=z['ntrain'],ntest=z['ntest'],main=main,fast=fast,match=match,source=row[15],line=row[16],file=p.name))
assert len(out)==24
def avg(ls):return mean(ls) if len(ls)==3 and None not in ls else None
def summary(key):
 return [[avg([x[key][k] for x in out if x['name']==n]) for n in names] for k in range(4)]
def fmt(v):return '--' if v is None else f'{v:.2f}'
def export(key):
 res=summary(key)
 print(key)
 for m,vals in zip(mtd,res):print(m,*map(fmt,vals))
 alt=key=='fast'
 if any(v is None for v in res[0]) and alt:return
 title='Sub-grouping strategies with the Cholesky-based solver in S1' if alt else 'Effect of the sub-grouping strategy on Spectral NFST in S1'
 foot=r'Each entry is the mean test macro-F1 (\%) over seeds 42, 43 and 44. The three grouping strategies use the listed $q$. None uses $q=1$.'
 if alt:foot+=r' All four rows use the same Cholesky-based solver. Its MaxST results differ from Table~7 on IoTID20, ToN-IoT and Edge-IIoTset.'
 else:
  foot+=r' The MaxST row reports the test results from Table~7.'
  if any(v is None for t in res for v in t):foot+=r' A dash indicates that a complete three-seed result with the Table~7 projection procedure is unavailable.'
 def line(k,vs):return k+' & '+' & '.join(vs)+r' \\'
 lines=[r'% Requires booktabs.',r'\begin{table*}[!htbp]',r'\centering',r'\caption{'+title+r'. Test macro-F1 (\%). The kernel and preprocessing are fixed within each dataset.}',r'\label{tab:ablation_grouping'+('_chol' if alt else '')+'}',r'\footnotesize',r'\setlength{\tabcolsep}{2pt}',r'\renewcommand{\arraystretch}{1.12}',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}',r'\toprule',line('Sub-grouping',names),r'\midrule',line('$q$',map(str,q)),r'\midrule']
 for label,vals in zip([r'None ($q=1$)','Random',r'$k$-means',r'\textbf{MaxST (ours)}'],res):
  lines.append(line(label,map(fmt,vals)))
 lines.extend([r'\bottomrule',r'\end{tabular*}',r'\par\smallskip',r'\begin{minipage}{\textwidth}',r'\footnotesize\raggedright',foot,r'\end{minipage}',r'\end{table*}'])
 tex='\n'.join(lines)+'\n'
 assert tex.count('{')==tex.count('}') and tex.count('&')==48
 (dest/('Table9_Cholesky.tex' if alt else 'Table9_S1.tex')).write_text(tex,encoding='utf8')
export('main')
with (dest/'Table9_S1_by_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.writer(f)
 wr.writerow(['dataset','seed','q_grouped','gamma','scaler','poly','kernel','n_train','n_test',*['S1_'+k+'_F1_pct' for k in mtd],'Table7_file','Table7_line'])
 for x in out:
  wr.writerow([x[k] for k in ['ds','seed','q','gamma','scaler','poly','kernel','ntrain','ntest']]+x['main']+[x['source'],x['line']])
if all(x['fast'][0]!=None for x in out):
 with (dest/'Table9_by_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f)
  wr.writerow(['dataset','seed','q_grouped','gamma','scaler','poly','kernel','n_train','n_test',*['S1_'+k+'_F1_pct' for k in mtd],*['Cholesky_'+k+'_F1_pct' for k in mtd],'same_MaxST_as_Table7','Table7_file','Table7_line','grouping_log'])
  for x in out:
   wr.writerow([x[k] for k in ['ds','seed','q','gamma','scaler','poly','kernel','ntrain','ntest']]+x['main']+x['fast']+[x[k] for k in ['match','source','line','file']])

