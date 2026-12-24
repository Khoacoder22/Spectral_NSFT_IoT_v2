import os
import sys
import csv
import json
import hashlib
from pathlib import Path
from time import perf_counter
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
root=Path(r"D:\Research-new\Spectral-NFST")
sys.path.insert(0,str(root/"code"))
import numpy as np
from cpai.datasets import load_dataset
from run_table7_2k_12models import split
from run_table7_s1_equal_tuning import prepare
from cpai.models import SpectralNFST
from sklearn.metrics import f1_score
work=Path(__file__).resolve().parent
def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def settings():
    rows=records(root/"results"/"table10_s2_complete"/"s1_settings.csv")
    return {r["dataset"]:r for r in rows if r["model"]=="Spectral NFST"}
def run(ds):
    cfg=settings()[ds]
    name,limit=ds.rsplit("_",1)
    param=json.loads(cfg["params"])
    refs={int(r["seed"]):r for r in records(root/"results"/cfg["source"]) if r["model"]=="Spectral NFST" and r["dataset"] in (ds,name)}
    assert len(refs)==3
    df,_=load_dataset(name,limit=int(limit))
    for seed in [42,43,44]:
        start=perf_counter()
        X,y,T,z=prepare(split(df,seed,False),cfg["scaler"],int(cfg["poly"]),seed,False)
        ref=refs[seed]
        assert len(y)==int(ref["n_train"]) and len(z)==int(ref.get("n_eval") or ref["n_test"])
        unique,idx,inv,cnt=np.unique(X,axis=0,return_index=True,return_inverse=True,return_counts=True)
        mixed=np.unique(inv[np.where(y!=y[idx[inv]])[0]]).size
        byclass=[(int(sum(y==cl)),int(len(np.unique(inv[y==cl])))) for cl in np.unique(y)]
        with np.load(work/f"{ds}_{seed}.npz") as before:
            same=[np.array_equal(a,before[k]) for k,a in zip(["X","y","T","z"],[X,y,T,z])]
        print(ds,seed,X.shape,len(unique),mixed,same,round(perf_counter()-start,1),flush=True)
        np.savez(work/f"{ds}_{seed}.npz",X=X,y=y,T=T,z=z,idx=idx,inv=inv,cnt=cnt,reference=float(ref["macro_f1"]))
if __name__=="__main__":
    for ds in (sys.argv[1:] or list(settings())):
        run(ds)
