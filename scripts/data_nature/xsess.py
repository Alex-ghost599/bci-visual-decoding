# Cross-session / cross-day recentering demo on cached out-of-sample STACK-k (M3) embeddings. CPU, light.
import numpy as np, pandas as pd, glob, collections
BIDS='/workspace/data/bci/things-eeg2-raw/bids'; EMB='/workspace/data/bci/emb/STACKk'
PERM=(3,0,2,1)
perm=np.random.RandomState(20261205).permutation(1654); val=np.sort(perm[:200]); trc=np.sort(perm[200:])
def sesmap(sub):
    occ=collections.defaultdict(list)
    for ses in range(1,5):
        for f in sorted(glob.glob(f'{BIDS}/{sub}/ses-{ses:02d}/eeg/*task-train_run-*_events.tsv')):
            run=int(f.split('run-')[1][:2]); d=pd.read_csv(f,sep='\t',usecols=['onset','trial_type','tot_img_number'])
            d=d[d.trial_type=='image']
            for img,on in zip(d.tot_img_number.astype(int)-1,d.onset): occ[img].append((ses,run,on))
    S=np.zeros((16540,4),np.int8)
    for img,o in occ.items():
        if len(o)!=4: continue
        o.sort()
        for r in range(4): S[img,r]=o[PERM[r]][0]
    return S
def norm(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
rng=np.random.RandomState(0)
print('--- accuracy by query session (u=all)')
bys=np.zeros((10,4))
for s in range(1,11):
    sub=f'sub-{s:02d}'; z=np.load(f'{EMB}/{sub}.npz'); E=z['single'].astype(np.float32); T=norm(z['tgt'][:16540].astype(np.float32)); tm=z['tmean'].astype(np.float32)
    S=sesmap(sub); trimg=(trc[:,None]*10+np.arange(10)).ravel()
    ii=rng.choice(trimg,4000); rr=rng.randint(0,4,4000); u=E[ii,rr].mean(0)-tm
    h=np.zeros(4); n=np.zeros(4)
    for j in range(10):
        idx=val*10+j; G=T[idx]
        for r in range(4):
            e=norm(E[idx,r]-u[None]); hit=np.einsum('qhd,ghd->qg',e,G).argmax(1)==np.arange(200)
            for q in range(4): m=S[idx,r]==q+1; h[q]+=hit[m].sum(); n[q]+=m.sum()
    bys[s-1]=100*h/n
print('per session mean', np.round(bys.mean(0),2), 'n users best session', collections.Counter(bys.argmax(1)+1))
print(np.round(bys,2))
