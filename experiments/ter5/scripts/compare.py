from analyze import *
from statistics import median
data=read(p/'reports/winners.csv')
peaks=read(p/'reports/separated.csv')
allrows={(r['key'],r['space'],r['mask'],r['seed']):r for r in data}
def group(r):
    return [v for v in peaks if (v['key'],v['space'],v['mask'],v['seed'])==(r['key'],r['space'],r['mask'],r['seed'])]
def folder(r):
    d,=(p/'runs'/r['job']).glob('_'.join([r['key'],r['space'],r['mask'],r['seed']])+'_*')
    return d
def changes(base,r):
    a=load(folder(base))
    b=load(folder(r))
    assert a.shape==b.shape
    src=maskdata(p/'inputs'/r['key'],r['mask'])
    bin0=float(np.float32(1/float(np.float32(float(obs[r['key']]['seconds'])))))
    banned=np.zeros(len(a),bool)
    for nh in range(3):
        _,_,edges,_=intervals(src,nh,bin0)
        m=a[:,7]==nh
        bins=np.rint(a[m,6]*2**nh/bin0).astype(int)
        banned[m]=np.searchsorted(edges,bins,side='right')%2==1
    same=(a[:,2:5]==b[:,2:5]).all(axis=1)
    assert same[:32].all() and (b[same,5]<=a[same,5]+1.e-5).all()
    assert (b[same & ~banned,5]==a[same & ~banned,5]).all()
    match=np.array([int(q['generation'])*32+int(q['chain']) for q in group(base)])
    return dict(v1_winner_now_masked=int(banned[match[0]]),v1_top12_masked=int(banned[match].sum()),v1_proposal_peaks_masked=int(banned.sum()),
                exact_same_proposals=int(same.sum()),exact_same_template_lower_score=int((same & (b[:,5]<a[:,5])).sum()))
pairs=[]
for (key,space,mask,seed),r in allrows.items():
    if mask=='v1':continue
    b=allrows[key,space,'v1',seed]
    pair=dict(observation=key,domain=space,seed=seed,variant=mask,templates=r['num_templates'],v1_hz=b['f_hz'],v1_snr=b['snr'],v1_possible=b['all_possible'],new_hz=r['f_hz'],new_snr=r['snr'],new_possible=r['all_possible'],delta=float(r['snr'])-float(b['snr']),**changes(b,r))
    pairs.append(pair)
save('comparison',pairs)
for typ in ['trialL','trialS','focusL','focusS']:
 for seed in ['20261231','20270101']:
    sel=[r for r in pairs if r['variant']==typ and r['seed']==seed]
    if not sel:continue
    print(typ,seed,len(sel),[(r['observation'],round(float(r['v1_snr']),2),round(float(r['new_snr']),2),r['new_possible']) for r in sel])
    print('median old/new',*[round(median(float(r[k]) for r in sel),3) for k in ('v1_snr','new_snr')], 'old winning bins removed',sum(r['v1_winner_now_masked'] for r in sel))
print('templates',sum(int(r['num_templates']) for r in data),'wall',sum(float(r['wall']) for r in data))
print('rate',median(float(r['rate']) for r in data))
