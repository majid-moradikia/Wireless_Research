"""Verify waveform raw count aggregation and summarize paired actual CTMC runs."""
from pathlib import Path
import numpy as np,pandas as pd,json
H=Path(__file__).resolve().parent
meta=json.loads((H/"path_waveform_provenance.json").read_text())
n=meta["n"];channels=meta["channels"];P=meta["p"]
assert len(meta["groups"])==6
v=("gated","average","energy_matched_average","scalar_average")
raw={}
for g in meta["groups"]:
    x=g["start"];t=g["tau_us"]
    f=np.load(H/g["raw_file"])
    assert len(f["exact_U"])==n and tuple(f["channels"])==tuple(channels)
    raw[t,x]={k:f[k] for k in ("exact_U","sampled_U","admitted_fraction","end","DATA_jumps","subevent_jumps",*v)}
p=pd.read_csv(H/"conditional_per.csv");k=pd.read_csv(H/"endpoint_kernel.csv")
s=pd.read_csv(H/"stationary_per.csv");a=pd.read_csv(H/"stationary_paired_differences.csv")
for (t,x),r in raw.items():
 for j,c in enumerate(channels):
  for var in v:
   allrow=p.query("tau_us==@t and start==@x and channel==@c and stratum=='all' and variant==@var").iloc[0]
   assert allrow.errors==r[var][:,j].sum() and allrow.n==n
   ks=k.query("tau_us==@t and start==@x and channel==@c and variant==@var")
   assert ks.joint_fail_count.sum()==allrow.errors and ks.n_end.sum()==n
   assert abs(ks.F_joint_estimate.sum()-allrow.per)<1e-14
   st=s.query("tau_us==@t and channel==@c and variant==@var").iloc[0]
   expected=(1-P)*raw[t,0][var][:,j].mean()+P*raw[t,1][var][:,j].mean()
   assert abs(st.stationary_per-expected)<1e-14
summary=[]
for t in sorted(set(x[0] for x in raw)):
 print(f"\nTAU={t/1000:g} ms, weighted p=.1")
 spp=s[s.tau_us==t].pivot(index="channel",columns="variant",values="stationary_per")
 g=a.query("tau_us==@t and variant_a=='gated' and variant_b=='average'").set_index("channel")
 h=a.query("tau_us==@t and variant_a=='gated' and variant_b=='energy_matched_average'").set_index("channel")
 tab=spp.join(g[["difference","pointwise_stratified_ci95_lo","pointwise_stratified_ci95_hi"]].rename(columns={"difference":"delta_gated_avg","pointwise_stratified_ci95_lo":"paired_lo","pointwise_stratified_ci95_hi":"paired_hi"}))
 tab=tab.join(h[["difference","pointwise_stratified_ci95_lo","pointwise_stratified_ci95_hi"]].rename(columns={"difference":"delta_gated_energy","pointwise_stratified_ci95_lo":"energy_lo","pointwise_stratified_ci95_hi":"energy_hi"}))
 print((tab*100).to_string(float_format=lambda x:f"{x:.5g}"))
 for x in (0,1):
  r=raw[t,x]
  summary.append(dict(tau_us=t,start=x,n=n,end1=int(r["end"].sum()),data_jumps_ge2=int((r["DATA_jumps"]>=2).sum()),
    mean_U_exact=r["exact_U"].mean(),mean_U_admitted=r["admitted_fraction"].mean(),
    mean_abs_U_admitted_error=abs(r["admitted_fraction"]-r["exact_U"]).mean(),
    max_abs_U_admitted_error=abs(r["admitted_fraction"]-r["exact_U"]).max()))
 print("All-start strata underlying raw endpoint counts",[(x,int(raw[t,x]["end"].sum())) for x in (0,1)])
pd.DataFrame(summary).to_csv(H/"path_energy_summary.csv",index=False,float_format="%.17g")
print("\nPointwise 95% paired stationary intervals excluding zero (no multiplicity-adjusted claim):")
print(a[(a.pointwise_stratified_ci95_lo>0)|(a.pointwise_stratified_ci95_hi<0)].to_string(index=False,float_format=lambda x:f"{x:.6g}"))
print("\nAll observed PER and joint endpoint-count identities pass exact raw reaggregation; no waveforms/paths were reconstructed.")
