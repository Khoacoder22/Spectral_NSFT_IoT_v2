"""Run the S1 subgroup ablation on full training sets. See s1data.py for split preparation."""
from s1data import settings, work, np, json, perf_counter, SpectralNFST, f1_score, sys
from cpai.models import _maxst_components
from sklearn.cluster import KMeans
from scipy.linalg import eigh, qr, cho_solve
from scipy.linalg.lapack import dpotrf, dpotri, dpocon
from scipy.linalg.blas import dsymv, dsymm
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import gc
import traceback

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

def solve_projection(group, inverse, weights, solver, threads):
    # P expands unique rows with reciprocal sqrt multiplicities, so P.T @ P = I.
    # A = P.T @ K @ P and B = P.T @ H give the exact within-group scatter
    # A @ (I - B @ B.T) @ A, including duplicates split across groups.
    size = np.bincount(group)
    m = len(weights)
    g = len(size)
    B = np.zeros((m,g))
    np.add.at(B, (inverse,group), 1.)
    B /= weights[:,None]
    B /= np.sqrt(size)[None,:]
    lam, R = eigh(B.T @ B)
    is_one = (1-lam) < 1e-11
    U = B @ R[:,is_one]
    n_null = U.shape[1]
    extra = g - n_null
    # All zero eigenvectors span A^{-1} U. Remove A^{-1} sqrt(count)
    # to enforce the centered-kernel range of Spectral NFST.
    with threadpool_limits(limits=threads,user_api="blas"):
        if "chol" in solver:
            raw = cho_solve((solver["chol"],True), U, check_finite=False)
        else:
            raw = dsymm(1., solver["inv"], np.asfortranarray(U), lower=1)
    null_basis = qr(raw,mode="economic")[0]
    constant = raw @ (U.T @ weights)
    constant /= np.linalg.norm(constant)
    qnull = qr((null_basis.T @ constant)[:,None], mode="full")[0][:,1:]
    keep = null_basis @ qnull
    diag = {"null_dim":n_null-1,"extra":extra}
    if not extra:
        return keep, B, size, diag
    if "inv" not in solver:
        with threadpool_limits(limits=threads,user_api="blas"):
            invA,info = dpotri(solver.pop("chol"),lower=1,overwrite_c=1)
        if info: raise ArithmeticError(("dpotri",info))
        solver["inv"] = invA
    invA = solver["inv"]
    # The pseudoinverse of the scatter on its range is the projected
    # A^{-1} (I-BB.T)^+ A^{-1}. Its largest eigenpairs supply exactly
    # the missing smallest positive within-scatter eigenpairs.
    factors = -np.ones_like(lam)
    factors[~is_one] = 1/(1-lam[~is_one])
    low = B @ R
    def project(v):
        return v - null_basis @ (null_basis.T @ v)
    def matvec(x):
        v = dsymv(1.,invA,project(x),lower=1)
        v += low @ (factors * (low.T @ v))
        return project(dsymv(1.,invA,v,lower=1))
    L = LinearOperator((m,m), matvec=matvec,dtype=np.float64)
    with threadpool_limits(limits=threads,user_api="blas"):
        val, V = eigsh(L,k=extra+1,which="LA",tol=1e-9,ncv=max(24,2*extra+8),maxiter=800,
                       v0=np.random.default_rng(812).normal(size=m))
    diag["cutoff_ratio"] = float(val[0]/val[1])
    diag["largest_selected_scatter"] = float(1/val[1])
    proj = np.column_stack((keep,V[:,1:]))
    return proj, B, size, diag

def run(ds,seed,threads=2):
    out=work/f"{ds}_{seed}_q2g074.json"
    if out.exists():
        print("SKIP",out.stem,flush=True)
        return
    tic=perf_counter()
    def log(*args):
        print(ds,seed,round(perf_counter()-tic,1),*args,flush=True)
    cfg=settings()[ds]
    params=json.loads(cfg["params"])
    assert ds=='UNSW_NB15_1000'
    params.update(n_components=2,gamma=0.074)
    q=params["n_components"]
    with np.load(work/f"{ds}_{seed}.npz") as pack:
        X,y,T,z,idx,inverse,cnt=[pack[k] for k in ("X","y","T","z","idx","inv","cnt")]
        reference=json.loads((work.parent/f"unsw_q2_selected_{seed}.json").read_text())
        assert all(reference[k]==v for k,v in params.items())
        assert reference["n_train"]==len(y) and reference["n_eval"]==len(z)
        ref=reference['macro_f1']
    W=np.sqrt(cnt.astype(float))
    unique=X[idx]
    estimator=SpectralNFST(**params)
    estimator._resolve_gamma(X)
    log("kernel",len(X),len(unique))
    K=estimator._spectral_kernel(unique)
    groups, parents=partitions(X,y,q,seed,K,inverse)
    log("partitions done")
    K *= W[:,None]
    K *= W[None,:]
    norm = K.sum(axis=0).max()
    with threadpool_limits(limits=threads,user_api="blas"):
        factor,info=dpotrf(K.T,lower=1,clean=0,overwrite_a=1)
        if info: raise ArithmeticError(("dpotrf",info))
        rcond,info=dpocon(factor,norm,uplo='L')
        if info: raise ArithmeticError(("dpocon",info))
    del K
    solver={"chol":factor}
    del factor
    log("rcond",rcond)
    rows={}
    projections=[]
    for strategy,ids in groups.items():
        proj, B, size, diag=solve_projection(ids,inverse,W,solver,threads)
        if proj.shape[1]!=len(parents)-1 or np.linalg.norm(proj.T@proj-np.eye(proj.shape[1]))>1e-6:
            raise ArithmeticError("Bad projection")
        log(strategy,diag)
        projections.append((strategy,proj,B,size,diag))
    del solver
    gc.collect()
    # Project original training and test similarities in bounded blocks.
    all_proj=np.column_stack([p[1] for p in projections])
    all_proj *= W[:,None]
    def embed(F):
        result=np.empty((len(F),all_proj.shape[1]))
        for i in range(0,len(F),768):
            sub=F[i:i+768]
            sims=estimator._spectral_kernel(sub,unique)
            result[i:i+len(sub)]=sims @ all_proj
            del sims
        return np.hsplit(result,len(groups))
    train=embed(unique)
    test=embed(T)
    for (strategy,proj,B,size,diag),Y,Z in zip(projections,train,test):
        centers=(B.T@(W[:,None]*Y))/np.sqrt(size[:,None])
        pred=parents[cdist(Z,centers).argmin(axis=1)]
        f1=float(100*f1_score(z,pred,average="macro",zero_division=0))
        residual=Y[inverse]-centers[groups[strategy]]
        scatter=np.sum(residual**2,axis=0)
        diag["null_error"]=float(np.max(scatter[:diag["null_dim"]],initial=0.))
        diag["max_scatter"]=float(scatter.max())
        log(strategy,"macro_f1",f1,"baseline",ref,"error",diag["null_error"])
        rows[strategy]={"f1":f1,**diag}
    saved=dict(dataset=ds,seed=seed,params=params,ntrain=len(y),ntest=len(z),rcond=rcond,reference=ref,metrics=rows)
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved,indent=2),encoding="utf8")
    tmp.replace(out)
    log("done, MaxST delta",rows["MaxST"]["f1"]-ref)

if __name__=="__main__":
    for ds in (["UNSW_NB15_1000"]):
        for seed in [42,43,44]:
            try:
                run(ds,seed)
            except Exception:
                traceback.print_exc()
            gc.collect()
