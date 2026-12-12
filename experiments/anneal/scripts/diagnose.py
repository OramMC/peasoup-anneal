"""Compare matched windows and search prefixes. Harmonic compatibility is exploratory."""
from pathlib import Path
import csv
import gzip
import numpy as np
from statistics import median
root=Path(__file__).resolve().parents[1]
out=root/'reports'
def load(path):
    with path.open() as f: return list(csv.DictReader(f))
def save(stem,records):
    with (out/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
def identity(r):
    return r['case'],r['seed'],r['arm']
summ={identity(r):r for r in load(out/'real_rows.csv')}
assert len(summ)==105
cases=['ae','at','N','side','ae_open','ae_all','ae_I4']
ae=float(next(r['center_hz'] for r in summ.values() if r['case']=='ae'))
f4=4*104.500396595
def match(f):
    if abs(f-ae)<=.01:return 'ae_f'
    if abs(f-2*ae)<=.02:return 'ae_2f'
    if abs(f-3*ae)<=.03:return 'ae_3f'
    if abs(f-f4)<=.16:return 'I_4f_window'
    return 'other'
def target(m): return m in ('ae_f','ae_2f','ae_3f')
top=load(out/'real_top8.csv')
rows=[];detail=[];pairs=[];full={}
for case in cases:
    path,=(root/'runs').glob('*/'+case+'/pilot_scores.csv.gz')
    with gzip.open(path,'rt') as f:
        next(f)
        arr=np.array([[float(l[0]),ord(l[1])-65,*map(float,l[2:])] for l in csv.reader(f)]).reshape(15,8000,13)
    for x in arr:
        seed=str(int(x[0,0])); arm='ABCDE'[int(x[0,1])]
        key=(case,seed,arm)
        s=summ[key]
        g=int(s['g']); nch=int(s['chains'])
        assert int(x[-1,2])+1==len(x)//nch
        i=int(np.argmax(x[:,8]))
        assert g==x[i,2] and x[i,8]==float(s['snr'])
        win=x[i,8]; wfreq=x[i,9]
        for gen in [100,200,250,300,400,500]:
            if gen*nch>8000: continue
            prefix=x[:gen*nch]
            peak=prefix[np.argmax(prefix[:,8])]
            rest=x[gen*nch:]
            rows.append(dict(case=case,seed=seed,arm=arm,generations_evaluated=gen,evals=gen*nch,
                             best=peak[8],frequency=peak[9],best_ever=win,gain_later=win-peak[8],
                             new_best_later=int(win>peak[8]),
                             hits_so_far=int(np.sum((np.abs(prefix[:,9]-float(s['center_hz']))<=.01)&(prefix[:,8]>=9))) if case not in ['side','ae_all'] else '',
                             accept_pct_later=rest[:,11].mean()*100 if len(rest) else ''))
        if case.startswith('ae_'):
            vals=[r for r in top if identity(r)==key]
            flags=[match(float(r['f_hz'])) for r in vals]
            assert float(vals[0]['snr'])==win and float(vals[0]['f_hz'])==wfreq
            def rank(labels,minscore=9):
                return next((k for k,(v,m) in enumerate(zip(vals,flags),1) if m in labels and float(v['snr'])>=minscore),0)
            fundamental=np.abs(x[:,9]-ae)<=.01
            second=np.abs(x[:,9]-2*ae)<=.02
            fourth=np.abs(x[:,9]-f4)<=.16
            def best(mask):
                return x[mask,8].max() if mask.any() else ''
            detail.append(dict(case=case,seed=seed,arm=arm,top_frequency=wfreq,top_snr=win,top_nh=int(x[i,10]),
              compatible_band=match(wfreq),num_I4_window=int(fourth.sum()),num_ae_f=int(fundamental.sum()),
              num_ae_2f=int(second.sum()),best_f=best(fundamental),best_2f=best(second),
              f_rank_ge9=rank(['ae_f']),second_rank_ge9=rank(['ae_2f']),any_ae_rank_ge9=rank(['ae_f','ae_2f','ae_3f']),
              nearest_ae_offset_mhz=min(abs(float(v['f_hz'])/j-ae)*1000 for v in vals for j in [1,2,3])))
            if case=='ae_open':full[seed,arm]=x
            else:
                q=full[seed,arm]
                assert np.array_equal(q[:nch,5:8],x[:nch,5:8])
                pairs.append(dict(compare_to_ae_open=case,seed=seed,arm=arm,
                      same_coords=int(np.all(q[:,5:8]==x[:,5:8],axis=1).sum()),
                      same_rows=int(np.all(q==x,axis=1).sum()),
                      same_winner=int(np.array_equal(q[np.argmax(q[:,8]),5:11],x[i,5:11]))))
save('prefix',rows)
save('fullband',detail)
save('band_pairs',pairs)
for c in cases[:3]:
    for a in ['A','B']:
        val=[t for t in rows if t['case']==c and t['arm']==a and t['generations_evaluated']==300]
        print(c,a,'after 300', [round(t['gain_later'],4) for t in val], 'first 300 hits',[t['hits_so_far'] for t in val])
for case in cases[-3:]:
    val=[r for r in detail if r['case']==case]
    print(case,'winners',[(r['arm'],round(r['top_frequency'],4),r['any_ae_rank_ge9']) for r in val])
    for key in ('f_rank_ge9','second_rank_ge9','any_ae_rank_ge9'):
        print(key,'top1,top8',sum(v[key]==1 for v in val),sum(v[key]>0 for v in val))
    print('logical hits per window',[(k,sum(r[k] for r in val)) for k in ['num_I4_window','num_ae_f','num_ae_2f']])
for case in cases[-2:]:
    print(case, 'matched winners',sum(t['same_winner'] for t in pairs if t['compare_to_ae_open']==case))
