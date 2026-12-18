"""Read-only audit of a completed paired experiment, optionally against a second run."""
import argparse
from pathlib import Path
import sys
import json
import os

PAPER=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PAPER/"src"),str(PAPER/"scripts/stage24_25"),str(PAPER/"scripts/stage23")]
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
from scipy.stats import t

from run import validate, source_check
from models import ROOT, TRUTH, PROTOCOL, planned, forward, event_tables, tick_scores
from evaluate import build_schedules, digest


def read(folder,name):
    return pd.read_csv(folder/(name+".csv"),float_precision="round_trip")


def check_schedules(frame):
    """Compare all baseline activation traces to the frozen 21 Stage 23 pairs."""
    archived=json.loads((ROOT/"results/stage23/schedule_lock.json").read_text(encoding="utf-8"))
    factors=dict.fromkeys(["B2-A","B2-M","B5-R","B2-U"],1.)
    selected=frame.query("case=='nominal'").set_index(["uid","phase","policy","j"])
    n=0
    for row in archived:
        uid,p=row["uid"],row["phase"]
        if not uid or not p or row["tau_us"]!=2000:
            continue
        tables=event_tables(planned(uid), forward(p))
        base=[tick_scores(x,TRUTH) for x in tables]
        a=build_schedules("nominal",TRUTH,0,factors,base,None)
        for policy in ["B5-R","B2-A"]:
            maps=a[policy][0]
            assert digest(maps)==row["hashes"][policy]
            for j,trace in enumerate(maps):
                assert digest(trace)==selected.at[(uid,p,policy,j),"schedule_sha256"]
            n+=1
    assert n==42
    print("PASS all 42 original controller/link schedule hashes and 1,344 constituent traces")


def audit(folder, compare=None):
    info=validate(folder,"full",source_check())
    x=read(folder,"sessions")
    pairs=read(folder,"paired")
    assert len(x)==20832 and len(pairs)==21 and pairs.is_primary.sum()==1
    assert (x.actual_unconfirmed==x.actual_received_unconfirmed+x.miss_count).all()
    assert ((x.pass_pct+x.false_pass_pct)<=100+1e-10).all()
    assert (x.n_complete==119).all() and (x.n_frames==6000).all()
    assert x.query("case=='switch_delayed'").lag_transitions.gt(0).any()
    check_schedules(x)
    for pair in pairs.itertuples():
        wide=x[x["case"]==pair.case].pivot(index=["j","uid","phase"],columns="policy",values="risk_ppm")
        diff=wide["B5-R"]-wide[pair.comparator]
        assert diff.size==672 and not diff.isna().any()
        z=diff.groupby(level="j").mean().to_numpy()
        assert len(z)==32
        half=t.ppf(.975,31)*z.std(ddof=1)/np.sqrt(32)
        np.testing.assert_allclose([pair.delta_ppm,pair.lo_ppm,pair.hi_ppm],
                                   [z.mean(),z.mean()-half,z.mean()+half],atol=1e-10,rtol=1e-10)
    print("PASS 21 paired estimates and intervals. Negative favors B5-R.")
    b=pairs[pairs["case"]=="nominal"].set_index("comparator")
    for name,field,limit in [("B2-M","delta_frac36_pp",1.),("B2-U","delta_changes",1.)]:
        gap=b.loc[name,field]
        print(name,field,round(gap,6),"within mean tolerance" if abs(gap)<=limit else "outside mean tolerance")
    print(pairs.loc[pairs.comparator=="B2-M",["case","delta_ppm","lo_ppm","hi_ppm","p_holm"]].to_string(index=False))
    if compare:
        ref=json.loads((compare/"completed.json").read_text(encoding="utf-8"))
        assert ref["mode"]=="full" and ref["code"]==info["code"]
        for name in ["summary","cells","paired","blocks","curve","calibration"]:
            # This reference is only used AFTER study completion.
            actual,expected=read(folder,name),read(compare,name)
            pd.testing.assert_frame_equal(actual,expected,check_exact=False,rtol=1e-8,atol=1e-8)
        print("PASS independent aggregate reference. No test uses a required direction of effect.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--compare",type=Path)
    args=cli.parse_args()
    audit(args.folder,args.compare)
