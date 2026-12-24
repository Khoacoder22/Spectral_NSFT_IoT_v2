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

from ablate import partitions,eigh
from mapped import mapped_svd,disk
import shutil
import ctypes, subprocess
def mem():
 m=(ctypes.c_uint64*8)();m[0]=64;ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
 return m[2],m[4]
def run(row):
 ds,seed,gamma,qs=row[8],row[2],row[12],row[13]
 path=here/f'{ds}_{seed}_full.json'
 if path.exists():return
 t=time.monotonic()
 def log(*args):
  print(ds,seed,round(time.monotonic()-t,1),*args,flush=True)
 with np.load(g/f'{ds}_{seed}.npz') as p:
  X,y,T,z=[p[k] for k in ['X','y','T','z']]
  ref=float(p['reference'])
 n=len(y)
 assert abs(row[3]-ref)<1e-9
 params=dict(n_components=qs,gamma=gamma,kernel=row[11])
 est=SpectralNFST(**params); est._resolve_gamma(X)
 free,commit=mem()
 if commit < (n*n*8+680e6) or shutil.disk_usage(here).free < 25e9:
  log('SVD lacks memory available',free,commit,'needed',int(n*n*8+680e6))
  return
 log('kernel',n,free,commit)
 K=est._spectral_kernel(X)
 groups,parents=partitions(X,y,qs,seed,K,np.arange(n))
 labels,ids=np.unique(y,return_inverse=True)
 groups['None']=ids
 K-=K.mean(axis=1,keepdims=True)
 log('SVD')
 A=disk((n,n),'F')
 for j in range(0,n,256): A[:,j:j+256]=K[:,j:j+256]
 del K
 U,s=mapped_svd(A)
 del A
 rank=int(np.count_nonzero(s>n*np.finfo(np.float64).eps*s[0]))
 V=U[:,:rank];del U
 log('rank',rank)
 K=est._spectral_kernel(X)
 KV=disk((n,rank))
 np.matmul(K,V,out=KV)
 del K
 scores={}
 cross=est._spectral_kernel(X,T)
 for name,groups_id in groups.items():
  target=labels if name=='None' else parents
  m=len(target)
  size=np.bincount(groups_id).astype(float)
  H=np.zeros((n,m))
  H[np.arange(n),groups_id]=1/np.sqrt(size[groups_id])
  residual=disk((n,rank))
  np.matmul(H,H.T@KV,out=residual)
  np.subtract(KV,residual,out=residual)
  sw=disk((rank,rank),'F')
  np.matmul(residual.T,residual,out=sw)
  del residual
  log('eigh',name)
  values,alpha=eigh(sw,overwrite_a=True,subset_by_index=(0,m-2),check_finite=False)
  del sw
  proj=V@alpha
  centers=(H/np.sqrt(size)).T@(KV@alpha)
  test=cross.T@proj
  pred=target[cdist(test,centers).argmin(axis=1)]
  f=float(f1_score(z,pred,average='macro',zero_division=0)*100)
  log(name,f,'target MaxST',ref)
  if name=='MaxST' and abs(f-ref)>1e-8:
   log('reference inconsistent')
   return
  scores[name]={'f1':f}
  tmp=path.with_suffix('.partial')
  tmp.write_text(json.dumps(dict(dataset=ds,seed=seed,params=params,ntrain=n,ntest=len(z),reference=ref,rank=rank,metrics=scores)))
 tmp.replace(path)
 subprocess.run([sys.executable,str(here/'table9.py')],check=True)
if __name__=='__main__':
 with threadpool_limits(limits=1,user_api='blas'):
  for i in map(int,sys.argv[1:]):
   run(spec[i])
   gc.collect()



