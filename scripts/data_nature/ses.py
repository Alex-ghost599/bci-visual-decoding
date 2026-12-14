import pandas as pd, numpy as np, glob, collections
root='/workspace/data/bci/things-eeg2-raw/bids'
for s in (1,5):
    sub=f'sub-{s:02d}'; occ=collections.defaultdict(list)
    for ses in range(1,5):
        for f in sorted(glob.glob(f'{root}/{sub}/ses-{ses:02d}/eeg/*task-train_run-*_events.tsv')):
            run=int(f.split('run-')[1][:2]); d=pd.read_csv(f,sep='\t'); d=d[d.trial_type=='image']
            for img,on in zip(d.tot_img_number.astype(int),d.onset): occ[img].append((ses,run,on))
    pat=collections.Counter(); runpat=collections.Counter()
    for img,o in occ.items():
        if len(o)!=4: continue
        o.sort(); pat[tuple(x[0] for x in o)]+=1
        runpat['same run' if o[0][1]==o[1][1] else 'diff run']+=1
    print(sub, pat.most_common(6), runpat)
    # sequence gap
    d=pd.read_csv(glob.glob(f'{root}/{sub}/ses-01/eeg/*task-train_run-01_events.tsv')[0],sep='\t')
    on=d.onset.values; g=np.diff(on); print(' gaps >0.35s: n',(g>0.35).sum(),'median',np.median(g[g>0.35]), 'run dur s', on[-1]-on[0], 'n blocks', d.block.max(), 'seq per block', d.groupby('block').sequence.max().median())
    d=pd.read_csv(glob.glob(f'{root}/{sub}/ses-01/eeg/*task-test_events.tsv')[0],sep='\t'); on=d.onset.values; print(' test run dur s', on[-1]-on[0])
