
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path.cwd()
CODE = ROOT / "code"
SOURCE = ROOT / "results" / "table10_s2_complete"
sys.path.insert(0, str(CODE))
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[name] = "1"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


# Preserve the other four methods as printed in the supplied S2 timing table.
TEX_TEMPLATE = r"""\begin{table*}[!htbp]
\centering
\caption{Mean fitting and test-set prediction times for open-set recognition (S2).}
\label{tab:s2_fit_predict}
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{10}{r}@{}}
\toprule
& \multicolumn{2}{c}{KNFST}
& \multicolumn{2}{c}{nNFST}
& \multicolumn{2}{c}{DOC}
& \multicolumn{2}{c}{OpenMax}
& \multicolumn{2}{c}{\textbf{Spectral NFST}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Dataset & Fit (s) & Test (ms) & Fit (s) & Test (ms) & Fit (s) & Test (ms)
        & Fit (s) & Test (ms) & Fit (s) & Test (ms) \\
\midrule
\multicolumn{11}{@{}l}{\textit{(a) One attack class withheld at a time}} \\
BoT-IoT & 391.98 & 195.36 & 56.51 & 1371.38 & 6.14 & 4.67 & 6.11 & 7.85 & 59.79 & 371.33 \\
IoTID20 & 330.81 & 214.90 & 60.32 & 4378.60 & 15.68 & 37.98 & 14.89 & 38.00 & 55.42 & 1088.38 \\
ToN-IoT & 2038.96 & 876.35 & 567.37 & 11144.44 & 18.28 & 27.36 & 8.23 & 15.22 & 716.40 & 4721.46 \\
N-BaIoT & -- & -- & 126.62 & 9595.98 & 9.00 & 23.12 & 9.10 & 25.20 & 140.27 & 4502.13 \\
CIC-IoT2023 & -- & -- & 132.96 & 4422.54 & 4.59 & 8.18 & 4.63 & 9.59 & 171.04 & 2179.37 \\
Edge-IIoTset & -- & -- & 267.19 & 6893.12 & 7.50 & 11.44 & 7.68 & 15.84 & 323.71 & 2007.45 \\
5G-NIDD & -- & -- & 55.10 & 2599.03 & 4.63 & 8.18 & 4.78 & 10.10 & 53.75 & 629.02 \\
UNSW-NB15 & -- & -- & 23.85 & 1501.60 & 3.44 & 6.18 & 3.54 & 7.19 & 22.16 & 366.69 \\
\midrule
\multicolumn{11}{@{}l}{\textit{(b) Whole attack families withheld}} \\
Edge-IIoTset & -- & -- & 185.54 & 6724.53 & 6.56 & 11.35 & 6.73 & 15.42 & 313.79 & 2167.03 \\
\bottomrule
\end{tabular*}
\par\smallskip
\begin{minipage}{\textwidth}
\footnotesize\raggedright
Times are averaged over seeds 42, 43 and 44 and the withheld classes or families.
Fit time is in seconds. Test time is in milliseconds for the entire test split.
OpenMax fitting includes CNN training and Weibull fitting.
Both columns exclude preprocessing and threshold calibration.
A dash indicates that the original run did not record the time.
\end{minipage}
\end{table*}"""
DISPLAY = {
    'N_BaIoT_1000': 'N-BaIoT', 'CIC_IoT2023_1000': 'CIC-IoT2023',
    'Edge_IIoTset_1000': 'Edge-IIoTset', '5G_NIDD_1000': '5G-NIDD',
    'UNSW_NB15_1000': 'UNSW-NB15',
}

def save_table(out, summary):
    groups = {(r['dataset'],r['protocol']):r for r in summary}
    panel = 'class'
    lines = []
    filled = 0
    for line in TEX_TEMPLATE.splitlines():
        if '(b) Whole attack families' in line:
            panel = 'family'
        if ' & -- & -- & ' in line:
            name = line.split(' & ', 1)[0]
            ds = next(k for k,v in DISPLAY.items() if v == name)
            block = groups[ds,panel]
            if block['verified'] == block['expected']:
                line = line.replace(' & -- & -- & ',f" & {block['fit_s']:.2f} & {block['test_ms']:.2f} & ",1)
                filled += 1
        if line.startswith('A dash indicates'):
            if filled:
                lines.append('Missing KNFST times were remeasured using the original splits and settings.')
            if filled == 6:
                continue
            line = 'A dash indicates an unavailable or unverified time.'
        lines.append(line)
    dest = out/'S2_Fit_Test_updated.tex'
    temp = dest.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temp.replace(dest)
    return filled

def job_key(r):
    return (r["dataset"], r["held_out"], int(r["seed"]), r["kernel"], r["gamma"],
            r["scaler"], r["poly"])

def measure(frame, row):
    import numpy as np
    import run_table8_knfst_nnfst_s2 as s2
    dataset = row["dataset"].rsplit("_", 1)[0]
    held = row["held_out"].split("+")
    x,y,cal,test,truth,enc = s2._prepare_multinovelty_data(
        frame, dataset, held, int(row["poly"]), row["kernel"], row["scaler"], int(row["seed"]))
    if x.shape != (int(row["n_train"]), int(row["n_features"])) or set(held) & set(enc.classes_):
        raise RuntimeError("Training split differs from the original.")
    t0 = perf_counter()
    model = s2.fit_knfst(x, y, row["kernel"], float(row["gamma"]))
    t1 = perf_counter()
    _, cs = s2.predict_knfst(model, cal)
    threshold = float(np.quantile(cs, 1 - s2.TARGET_FPR))
    t2 = perf_counter()
    pred, scores = s2.predict_knfst(model, test)
    t3 = perf_counter()
    auc, f1, _ = s2.metrics_at_calibrated_threshold(truth, scores, pred, cs)
    reject = scores > threshold
    metrics = dict(AUROC=auc, OS_F1=f1, NDR=100 * float(reject[truth == -1].mean()),
                   KRR=100 * float(reject[truth != -1].mean()))
    delta = max(abs(v - float(row[k])) for k,v in metrics.items())
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError("Non-finite scores")
    return dict(fit_seconds=t1-t0, calibration_seconds=t2-t1, predict_seconds=t3-t2,
                max_metric_delta_pp=delta, **metrics)

def report(out,rows,cache):
    details=[]
    for r in rows:
        line={k:r[k] for k in ("dataset","protocol","held_out","seed")}
        original=bool(r["fit_seconds"])
        result=r if original else (json.loads(cache(r).read_text()) if cache(r).is_file() else {})
        status="original" if original else "missing" if not result else (
            "review" if result["max_metric_delta_pp"]>1e-6 else "remeasured")
        details.append(dict(**line,status=status,**{k:result.get(k,"") for k in
                            ("fit_seconds","calibration_seconds","predict_seconds","max_metric_delta_pp")}))
    summary=[]
    for d,p in dict.fromkeys((r["dataset"],r["protocol"]) for r in rows):
        block=[r for r in details if (r["dataset"],r["protocol"])==(d,p)]
        ok=[r for r in block if r["status"] in ("original","remeasured")]
        complete=len(ok)==len(block)
        summary.append(dict(dataset=d,protocol=p,verified=len(ok),expected=len(block),
            fit_s=mean(float(r["fit_seconds"]) for r in ok) if complete else "",
            test_ms=1000*mean(float(r["predict_seconds"]) for r in ok) if complete else "",
            review=sum(r["status"]=="review" for r in block)))
    save_csv(out/"timings.csv",details)
    save_csv(out/"summary.csv",summary)
    return save_table(out,summary)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    src = SOURCE / "test_runs.csv"
    if not src.is_file():
        parser.error("Run from the Spectral-NFST root containing results/table10_s2_complete.")
    rows = [r for r in read_csv(src) if r["model"]=="KNFST"]
    if len(rows)!=189 or any(bool(r["fit_seconds"])!=bool(r["predict_seconds"]) for r in rows):
        raise ValueError("Unexpected KNFST timing coverage")
    protocol = json.loads((SOURCE/"protocol.json").read_text(encoding="utf-8-sig"))
    for files,folder in (("code", CODE), ("datasets", ROOT/"data")):
        for file,expected in protocol[files].items():
            if digest(folder/file) != expected:
                raise RuntimeError(f"Input has changed: {file}")
    if digest(src)[:12] != '40952f94b755':
        raise ValueError("The source table differs from the original Table 10. Check the results before merging.")
    out = ROOT/"results"/"timing_knfst_s2"/(digest(src)[:12]+"_"+digest(Path(__file__))[:10])
    def cache(r):
        idx = hashlib.sha256(json.dumps(job_key(r)).encode()).hexdigest()[:24]
        return out/(idx+".json")
    pending = {}
    for r in rows:
        if not r["fit_seconds"] and not cache(r).exists():
            if r["implementation"]!="repo" or r["kernel"]!="rbf":
                raise ValueError("Unsupported missing fit")
            pending[job_key(r)] = r
    print("Missing original timing rows:",sum(not r["fit_seconds"] for r in rows))
    print("Unique remaining KNFST fits:",len(pending))
    print("Separate output:",out)
    if not args.run:
        return
    from cpai.datasets import load_dataset
    from filelock import FileLock
    from threadpoolctl import threadpool_limits
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/"timing.lock"),timeout=0), threadpool_limits(limits=1):
        previous = None
        jobs = sorted(pending.values(), key=lambda r:(r["dataset"],r["held_out"],r["seed"]))
        for i,r in enumerate(jobs[:args.limit],1):
            if cache(r).is_file():
                continue
            if previous!=r["dataset"]:
                ds,limit=r["dataset"].rsplit("_",1)
                frame,_=load_dataset(ds,limit=int(limit))
                previous=r["dataset"]
            print(f"[{i}/{len(jobs)}]",*job_key(r)[:3],flush=True)
            val=measure(frame,r)
            tmp=cache(r).with_suffix(".tmp")
            tmp.write_text(json.dumps(val,allow_nan=False),encoding="utf-8")
            tmp.replace(cache(r))
            print("Fit (s)",round(val["fit_seconds"],3),"Test (ms)",round(val["predict_seconds"]*1000,3))
            if val["max_metric_delta_pp"]>1e-6:
                print("WARNING: metrics differ from the original. This timing requires review.")
            filled=report(out,rows,cache)
            print(f"Completed KNFST timing groups: {filled}/6",flush=True)
        report(out,rows,cache)
        print(out/"S2_Fit_Test_updated.tex")
        print(out/"summary.csv")

if __name__=="__main__":
    main()
