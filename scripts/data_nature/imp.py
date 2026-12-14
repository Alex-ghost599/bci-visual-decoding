import pandas as pd, numpy as np
root='/workspace/data/bci/things-eeg2-raw/bids'
rows=[]
for s in range(1,11):
    for ses in range(1,5):
        e=pd.read_csv(f'{root}/sub-{s:02d}/ses-{ses:02d}/eeg/sub-{s:02d}_ses-{ses:02d}_space-CapTrak_electrodes.tsv',sep='\t')
        z=pd.to_numeric(e.impedance,errors='coerce')
        rows.append((s,ses,len(z),z.isna().sum(),z.median(),z.mean(),z.max(),(z>25).sum(), e.loc[z.idxmax(),'name']))
df=pd.DataFrame(rows,columns='sub ses n nan med mean max n_gt25 worst'.split())
print(df.to_string(index=False))
# across-session correlation of per-electrode impedance within subject
