from pathlib import Path
import sys,os, json,gc, time
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
g=Path(r'C:\Users\Admin\Documents\Codex\2026-12-05\https-github-com-khoacoder22-spectral-nsft\work\grouping')
sys.path.insert(0,str(g))
from ablate import SpectralNFST,np,solve_projection,threadpool_limits,dpotrf,cdist,f1_score
here=Path(__file__).resolve().parent
src=json.loads((here/'data.json').read_text())
spec=[x for x in src['runs'] if x[1]=='Spectral NFST']

def run(row):
 ds,seed,gamma=row[8],row[2],row[12]
 out=here/f'{ds}_{seed}_none.json'
 if out.exists():return
 ti=time.monotonic()
 print(ds,seed,'start',flush=True)
 with np.load(g/f'{ds}_{seed}.npz') as pack:
  X,y,T,z,idx,inv,cnt=[pack[k] for k in ('X','y','T','z','idx','inv','cnt')]
 params=dict(gamma=gamma,kernel=row[11],n_components=1)
 model=SpectralNFST(**params)
 model._resolve_gamma(X)
 W=np.sqrt(cnt.astype(float))
 U=X[idx]
 labels,ids=np.unique(y,return_inverse=True)
 K=model._spectral_kernel(U)
 K*=W[:,None];K*=W[None,:]
 with threadpool_limits(limits=5,user_api='blas'):
  L,info=dpotrf(K.T,lower=1,clean=0,overwrite_a=1)
  assert not info
  del K
  solver={'chol':L}
  del L
  proj,B,size,diag=solve_projection(ids,inv,W,solver,5)
  del solver
  assert proj.shape[1]==len(labels)-1
  proj*=W[:,None]
  def embed(F):
   return np.vstack([model._spectral_kernel(F[i:i+512],U)@proj for i in range(0,len(F),512)])
  train=embed(U)
  test=embed(T)
  centers=B.T@(W[:,None]*train)/np.sqrt(size[:,None])
  pred=labels[cdist(test,centers).argmin(axis=1)]
  f=float(100*f1_score(z,pred,average='macro',zero_division=0))
  out.write_text(json.dumps(dict(dataset=ds,seed=seed,params=params,macro_f1=f,train=len(y),test=len(z),diag=diag)))
  print(ds,seed,f,round(time.monotonic()-ti,1),flush=True)
for i in [0,4,6,3,7,1,5,2]:
 for row in spec[i*3:i*3+3]:
  run(row)
  gc.collect()
