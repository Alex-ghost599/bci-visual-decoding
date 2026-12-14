import pandas as pd, numpy as np
root='/workspace/data/bci/things-eeg2-raw/bids'
tot=[];gaps=[];within=[]
for s in range(1,11):
    st=[];en=[]
    for ses in range(1,5):
        d=pd.read_csv(f'{root}/sub-{s:02d}/ses-{ses:02d}/sub-{s:02d}_ses-{ses:02d}_scans.tsv',sep='\t')
        d.columns=[c.strip('﻿') for c in d.columns]
        t=pd.to_datetime(d.acq_time); st.append(t.min()); 
        last=d.loc[t.idxmax(),'filename']; en.append(t.max()+pd.Timedelta(seconds=300 if 'rest' in last else 1150))
    dur=[(e-b).total_seconds()/3600 for b,e in zip(st,en)]
    order=np.argsort(st); days=sorted(set(x.date() for x in st))
    tot.append(sum(dur)); 
    print(f'sub-{s:02d} session hours', np.round(dur,2), 'sum %.1f'%sum(dur), 'days', [str(d) for d in days], 'day gap', (days[-1]-days[0]).days, 'chronological order', list(order+1))
print('mean total h %.1f'%np.mean(tot))
