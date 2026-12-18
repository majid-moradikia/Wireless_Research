"""From Paper_01_AFH: python -B scripts/stage24_25/run.py --mode smoke --out results/generated/check"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path[:0] = [str(HERE),str(PAPER/"src"),str(HERE.parent/"stage23")]
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["MPLBACKEND"]="Agg"

import numpy as np
import pandas as pd
import scipy

from afh.validation import new_destination
from evaluate import run_cell, anchor, paired_paths
from models import ROOT, GRID, PROTOCOL, setup, calibration_cell, lock, NAMES
import run23


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def source_check():
    """Fail closed on drift in the old benchmark, on a wrong checkout, or with -O."""
    check(__debug__, "Remove -O or PYTHONOPTIMIZE")
    setup()
    src = run23.check_inputs(ROOT)
    ref = ROOT/"results/stage23"
    checks = ref/"SHA256SUMS.txt"
    check(sha(checks)==PROTOCOL["stage23_sha256sums"], "Stage 23 manifest differs from the frozen study")
    for line in checks.read_text(encoding="utf-8").splitlines():
        expect, rel = line.split("  ",1)
        check(sha(ROOT/rel)==expect, f"Stage 23 file changed: {rel}")
    record = json.loads((ref/"completed.json").read_text(encoding="utf-8"))
    check(record["code"]==src,"Core source changed since Stage 23")
    files = [*HERE.glob("*.py"), HERE/"protocol.json"]
    return {p.name:sha(p) for p in sorted(files)}


def json_out(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def csv(frame, path):
    frame.to_csv(path, float_format="%.17g", index=False, lineterminator="\n")


def validate_rows(frame, counts, size):
    check(len(frame)==31*size*counts, "Unexpected row count")
    check(np.isfinite(frame.select_dtypes("number")).all().all(),"Non-finite metrics")
    check(frame.n_complete.eq(119).all(), "Invalid number of activation windows")
    check((frame.own_pass_pct + 1e-11 >= frame.false_pass_pct).all(),"Invalid false pass frequency")
    check((frame.pass_pct+frame.false_pass_pct<=100+1e-10).all(), "Inconsistent pass percentages")
    paired = frame[frame["case"].isin(["nominal","gamma"]) & (frame.policy!="B2-U")]
    check(paired.groupby(["uid","phase","j","policy"]).schedule_sha256.nunique().eq(1).all(),
          "Gamma was shown to the controller")
    if counts==32:
        check((frame.query("case == 'switch_delayed'").lag_transitions>0).any(),
              "Missing transitions during activation")
        # Full evaluation must recover every reference decision at 2 ms. No
        # held outcomes or archived schedules are used to choose the factor.
        locks=json.loads((ROOT/"results/stage23/schedule_lock.json").read_text(encoding="utf-8"))
        old=pd.read_csv(ROOT/"results/stage23/23_sessions.csv",float_precision="round_trip")
        baseline=old.query("uid>0 and phase>0 and tau_us==2000 and policy!='B0'")
        now=frame.query("case=='nominal' and policy in ['B5-R','B2-A']")
        x=now.merge(baseline,on=["uid","phase","j","policy"],validate="1:1",suffixes=("","_ref"))
        assert len(x)==1344 and len(locks)==96
        for key in ["changes","fallback_count","guard_holds"]:
            np.testing.assert_array_equal(x[key],x[key+"_ref"])
        np.testing.assert_allclose(x.frac36*6000,x.frames_K36,rtol=0,atol=1e-9)
        np.testing.assert_allclose(x.pass_pct/100,x.common_pass_fraction,rtol=0,atol=1e-12)


def validate(folder, mode, code):
    info=json.loads((folder/"completed.json").read_text(encoding="utf-8"))
    check(info["mode"]==mode and info["code"]==code,"Mode/source mismatch")
    for name,h in info["files"].items():
        check(Path(name).name==name and sha(folder/name)==h, "Output checksum failed: "+name)
    check(info["rows"] == (20832 if mode=="full" else 62),"Row count failed")
    return info


def study(mode, out, jobs, smoke=None):
    start=monotonic()
    code=source_check()
    if mode=="full":
        check(smoke is not None, "Supply --smoke <verified smoke folder>")
        validate(smoke,"smoke",code)
    folder=new_destination(out,ROOT)
    folder.mkdir(parents=True)
    count=32 if mode=="full" else 2
    master=PROTOCOL["seed_"+mode]
    links=list(product(PROTOCOL["held_uid"],PROTOCOL["both_phase_quarter_turns"]))
    if mode=="smoke":
        links=links[:1]
    plan=dict(mode=mode,code=code,links=links,seed=master,trajectories=count,protocol=PROTOCOL,
              python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
    json_out(folder/"plan.json",plan)
    json_out(folder/"anchor.json",anchor())
    print("PASS Stage 23 schedule hashes and replay for 64 archived sessions",flush=True)
    rows, curves=[], []
    # Spawn-safe on Windows. Every result is reduced in fixed link order.
    with ProcessPoolExecutor(max_workers=min(jobs,len(links))) as pool:
        calibration=[(u,p,count) for u,p in links]
        costs, frozen = lock(list(pool.map(calibration_cell,calibration)))
        csv(pd.DataFrame(dict(factor=GRID,frac36=costs[:,0],changes=costs[:,1])),folder/"calibration.csv")
        json_out(folder/"factor.json",frozen)
        frozen_hash=sha(folder/"factor.json")
        settings=dict(zip(NAMES,[1.,frozen["factor"],1.,frozen["changes_factor"]],strict=True))
        print("Frozen calibration",frozen,flush=True)
        tasks=[(u,p,count,master,settings) for u,p in links]
        for index, (part, curve) in enumerate(pool.map(run_cell, tasks),1):
            rows.extend(part)
            curves.append(curve)
            print(f"{mode} link {index:02d}/{len(links)} | {len(rows):,} rows | {monotonic()-start:.1f}s",
                  flush=True)
    check(sha(folder/"factor.json")==frozen_hash,"Locked factors changed")
    frame = pd.DataFrame(rows)
    validate_rows(frame,count,len(links))
    csv(frame,folder/"sessions.csv")
    csv(pd.DataFrame(np.mean(curves,axis=0),columns=["frac36","changes","model_ppm","pass_pct"])
        .assign(factor=GRID),folder/"curve.csv")
    meta=pd.DataFrame([dict(kind=kind, **path[-1]) for kind in ("nominal","switch","gamma","high_load")
                       for path in paired_paths(kind,count,master)])
    check(meta.groupby("j").uniform_sha256.nunique().eq(1).all(),"Unpaired draws")
    check(meta.groupby("j").collocated_sha256.nunique().eq(1).all(),"Unpaired collocated source")
    check(meta.uniform_sha256.nunique()==count,"History seeds repeated")
    csv(meta,folder/"traffic.csv")
    import report
    report.build(folder)
    check(source_check()==code,"Sources changed during the run")
    files={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    json_out(folder/"completed.json",dict(mode=mode,rows=len(rows),code=code,files=files))
    validate(folder,mode,code)
    print(f"PASS {mode} | {len(rows):,} rows | {monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=["smoke","full"],required=True)
    cli.add_argument("--out",type=Path, required=True)
    cli.add_argument("--smoke",type=Path,help="Completed smoke run, required for full")
    cli.add_argument("--jobs",type=int,choices=range(1,9),default=2)
    args=cli.parse_args()
    study(args.mode,args.out,args.jobs,args.smoke)
