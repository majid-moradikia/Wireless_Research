#!/usr/bin/env python3
"""Frozen 3x3 sampled occupancy/persistence stress grid; not a continuous certificate."""
from static_replay import *
import itertools
def main():
 t0=time.monotonic();codes=C.encode(plan_nominal());cases=['nominal','low_p','high_p','short_tau','long_tau','corner_005_1000','corner_005_4000','corner_015_1000','corner_015_4000'];worst=None;nom=None;meta=[];remap=json.loads((HERE/'remap.json').read_text());start=remap['start'];m=remap['chosen_map']
 for case in cases:
  _,f,p,tau=load_bank('train',case);ordered=luts(f,p)[1];events=ordered[codes];risk=means_exact(events,50)
  if nom is None:nom=risk.copy()
  worst=risk if worst is None else np.maximum(worst,risk)
  meta.append(dict(case=case,p=p,tau_us=tau,full_pass=int((risk[0]<=EPS).sum()),any_pass=int((risk.min(0)<=EPS).sum()),illustration_full_ppm=float(risk[0,start]*1e6),illustration_reduced_ppm=float(risk[m,start]*1e6)))
  print(case,meta[-1],round(time.monotonic()-t0,1),flush=True)
 pd.DataFrame(meta).to_csv(HERE/'robust_grid_per_case.csv',index=False)
 a=np.load(HERE/'static_arrays.npz');sel=a['g1_H50_choice'][3];k=np.arange(MOD);nomsel=sel>=0;nomgrid=worst[np.maximum(sel,0),k];best=worst[1:].argmin(0)+1
 robust=np.where(worst[0]<=EPS,0,np.where(worst[best,k]<=EPS,best,-1)).astype(np.int8)
 _,f,p,tau=load_bank('held');held=means_exact(luts(f,p)[1][codes],50);ok=robust>=0;rr=held[np.maximum(robust,0),k]
 summary=dict(starts=MOD,grid_points=len(cases),nominal_full_pass=int((nom[0]<=EPS).sum()),nominal_full_fails_grid=int(((nom[0]<=EPS)&(worst[0]>EPS)).sum()),nominal_selector_available=int(nomsel.sum()),nominal_selector_fails_grid=int((nomsel&(nomgrid>EPS)).sum()),robust_full=int((robust==0).sum()),robust_reduced=int((robust>0).sum()),robust_unavailable=int((~ok).sum()),robust_nominal_held_pass=int((ok&(rr<=EPS)).sum()),illustration_full_worst_ppm=float(worst[0,start]*1e6),illustration_reduced_worst_ppm=float(worst[m,start]*1e6))
 (HERE/'robust_grid_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 np.savez_compressed(HERE/'robust_grid_arrays.npz',choice=robust,worst_selected=np.where(ok,worst[np.maximum(robust,0),k],np.nan),nominal_held_selected=np.where(ok,rr,np.nan),nominal_choice_worst=np.where(nomsel,nomgrid,np.nan),worst_full=worst[0])
 assert (worst[np.maximum(robust,0),k][ok]<=EPS).all()
 print(summary,round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':main()
