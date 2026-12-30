from pathlib import Path
import sys,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analytic_kernel_inputs/correlation_investigation'))
from investigate_correlation import matrices, score,horizon,PI,ONE
here=Path(__file__).resolve().parent
df=pd.read_csv(here/'example_primary.csv')
assert len(df)==147 and not df.duplicated(['c0','map_id']).any()
f=matrices()[2.]
mu=PI@f@ONE
for i,row in df.iterrows():
    m=int(row.map_id[1:],16)
    used=tuple(k for k in range(37) if (m>>k)&1)
    hs=horizon(used,int(row.c0),50)
    df.loc[i,'exact_markov_risk']=score(f,hs).mean()
    df.loc[i,'exact_independent_risk']=np.prod(mu[hs],axis=1).mean()
for k in ['independent_risk','Markov_risk','exact_independent_risk','exact_markov_risk']:
    print(k,'MAE ppm mean, median,max',*[f'{v:.9f}' for v in [np.mean(abs(df[k]-df.held_risk))*1e6,np.median(abs(df[k]-df.held_risk))*1e6,np.max(abs(df[k]-df.held_risk))*1e6]])
    print('max absolute shift vs archived',max(abs(df[k]-df['independent_risk' if 'independent' in k else 'Markov_risk']))*1e6)
print('Threshold classifications shifted at 100 ppm:',sum((df.Markov_risk<=1e-4)!=(df.exact_markov_risk<=1e-4)),sum((df.independent_risk<=1e-4)!=(df.exact_independent_risk<=1e-4)))
print('Archived vs exact MAE relative improvements',1-np.mean(abs(df.Markov_risk-df.held_risk))/np.mean(abs(df.independent_risk-df.held_risk)),1-np.mean(abs(df.exact_markov_risk-df.held_risk))/np.mean(abs(df.exact_independent_risk-df.held_risk)))
print('Largest shift rows:')
for key,arc in [('exact_markov_risk','Markov_risk'),('exact_independent_risk','independent_risk')]:
    i=np.argmax(abs(df[key]-df[arc]))
    row=df.iloc[i]
    print(row[['c0','map_id',arc,key,'held_risk']].to_dict())
df.to_csv(here/'rescored_primary.csv',index=False)
