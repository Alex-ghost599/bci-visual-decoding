import pandas as pd, numpy as np, glob, os, collections
root='/workspace/data/bci/things-eeg2-raw/bids'
for s in range(1,11):
    sub=f'sub-{s:02d}'
    trainsets={}; out=[]
    allc=collections.Counter()
    for ses in range(1,5):
        d=f'{root}/{sub}/ses-{ses:02d}/eeg'
        tr=pd.concat([pd.read_csv(f,sep='\t') for f in sorted(glob.glob(d+'/*task-train_run-*_events.tsv'))])
        te=pd.read_csv(glob.glob(d+'/*task-test_events.tsv')[0],sep='\t')
        tri=tr[tr.trial_type=='image']; tei=te[te.trial_type=='image']
        ids=pd.to_numeric(tri.tot_img_number,errors='coerce').dropna().astype(int)
        c=collections.Counter(ids); allc.update(ids)
        trainsets[ses]=set(ids)
        tc=collections.Counter(pd.to_numeric(tei.tot_img_number).astype(int))
        soa=pd.to_numeric(pd.concat([tri.soa,tei.soa]),errors='coerce').dropna()
        dur=pd.concat([tri.duration,tei.duration])
        out.append(f'ses{ses}: train img trials={len(tri)} uniq={len(set(ids))} reps/img={sorted(set(c.values()))} targets_train={int((tr.trial_type=="target").sum())} | test trials={len(tei)} uniq={len(tc)} reps={sorted(set(tc.values()))} targets_test={int((te.trial_type=="target").sum())} | soa med={soa.median()*1000:.2f}ms p1-p99={soa.quantile(.01)*1000:.1f}-{soa.quantile(.99)*1000:.1f} dur med={dur.median()*1000:.1f}ms seqlen={tri.img_in_sequence.max()}')
    inter=[len(trainsets[a]&trainsets[b]) for a in range(1,5) for b in range(a+1,5)]
    print(sub, 'total train uniq', len(allc), 'reps dist', collections.Counter(allc.values()), 'pairwise session overlaps', inter)
    if s in (1,2): print('\n'.join(out))
