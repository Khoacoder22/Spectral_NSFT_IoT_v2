from pathlib import Path
import sys,os, json,gc, time
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'

import argparse, hashlib
code_dir=Path(__file__).resolve().parent
root=code_dir.parents[1]
here=root/'results'/'table9_s1'/'runs'
sys.path.insert(0,str(root/'code'))
import numpy as np
from cpai.models import SpectralNFST, _maxst_components
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
src=json.loads((here/'data.json').read_text())
spec=[x for x in src['runs'] if x[8]=='ToN_IoT_2000']
cache=Path.home()/'Documents/Codex/2026-12-05/https-github-com-khoacoder22-spectral-nsft/work/grouping'

def inputs(row):
 seed=row[2]
 file=cache/f"ToN_IoT_2000_{seed}.npz"
 if file.is_file():
  with np.load(file) as f:
   arrays=[f[k] for k in ('X','y','T','z')]
   if abs(float(f['reference'])-row[3])>1e-9: raise ValueError('Wrong Table 7 reference')
 else:
  from cpai.datasets import load_dataset
  from run_table7_2k_12models import split
  from run_table7_s1_equal_tuning import prepare
  df,_=load_dataset('ToN_IoT',limit=2000)
  arrays=prepare(split(df,seed,False),row[9],row[10],seed,False)
 digest=hashlib.sha256()
 for x in arrays: digest.update(x.tobytes())
 expected=json.loads((code_dir/'splits.json').read_text())[str(seed)]
 if digest.hexdigest()!=expected: raise ValueError(f'S1 data mismatch for seed {seed}')
 return arrays

STRATEGIES = ["MaxST", "Random", "k-means"]

def partitions(X, y, q, seed, kernel, inverse):
    rng = np.random.default_rng(seed)
    labels = np.unique(y)
    ids = {name: np.zeros(len(y), dtype=int) for name in STRATEGIES}
    for j, label in enumerate(labels):
        rows = np.flatnonzero(y == label)
        # Randomly permute balanced labels, with at most one member difference.
        ids["Random"][rows] = j*q + rng.permutation(np.arange(len(rows)) % q)
        model = KMeans(n_clusters=q, random_state=seed, n_init=10, algorithm="full")
        ids["k-means"][rows] = j*q + model.fit_predict(X[rows])
        locations = inverse[rows]
        affinity = kernel[np.ix_(locations, locations)]
        ids["MaxST"][rows] = j*q + _maxst_components(affinity, q)
        del affinity
    for name, group in ids.items():
        assert np.array_equal(np.unique(group), np.arange(len(labels)*q)), name
    return ids, np.repeat(labels,q)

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
 X,y,T,z=inputs(row)
 ref=row[3]
 n=len(y)
 assert abs(row[3]-ref)<1e-9
 params=dict(n_components=qs,gamma=gamma,kernel=row[11])
 est=SpectralNFST(**params); est._resolve_gamma(X)
 free,commit=mem()
 if commit < (n*n*8+680e6) or shutil.disk_usage(here).free < 25e9:
  log('SVD lacks memory available',free,commit,'needed',int(n*n*8+680e6))
  raise RuntimeError('Insufficient commit or free disk space')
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
  if name=='MaxST' and abs(f-ref)>=1e-9:
   raise ValueError('MaxST differs from Table 7. Check software versions and split.')
  scores[name]={'f1':f}
  tmp=path.with_suffix('.partial')
  tmp.write_text(json.dumps(dict(dataset=ds,seed=seed,params=params,ntrain=n,ntest=len(z),reference=ref,rank=rank,metrics=scores)))
 tmp.replace(path)
 subprocess.run([sys.executable,str(code_dir/'table9.py')],check=True)

if __name__=='__main__':
 if not __debug__: raise RuntimeError("Run without -O to keep reference checks enabled")
 parser=argparse.ArgumentParser(description="Complete Table 9 S1 on ToN-IoT")
 parser.add_argument('--check',action='store_true',help='Check inputs and SVD, then rebuild tables without training')
 parser.add_argument('--seeds',type=int,nargs='+',choices=[42,43,44],default=[42,43,44])
 args=parser.parse_args()
 with threadpool_limits(limits=1,user_api='blas'):
  if args.check:
   subprocess.run([sys.executable,str(code_dir/'mapped.py')],check=True)
  for row in spec:
   if row[2] not in args.seeds: continue
   if args.check:
    X,y,T,z=inputs(row)
    print('Verified',row[8],row[2],X.shape,T.shape,flush=True)
   else:
    run(row)
   gc.collect()
 subprocess.run([sys.executable,str(code_dir/'table9.py')],check=True)
