"""Report paired trial counts and exact discordant-pair test statistics for the predeclared injections."""
import math
import csv
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'reports'
def save(name,rows):
    with (p/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read(prefix,mode):
    rows=list(csv.DictReader((p/f'{prefix}_{mode}.csv').open()))
    assert len(rows)==320
    for j,r in enumerate(rows):
        assert int(r['rep'])==j//5 and r['arm']=='ABCDE'[j%5] and int(r['mode'])==mode
        assert int(r['budget'])=={'short':8000,'long':128000}[prefix]
    a={k:np.array([float(r[k]) for r in rows]).reshape(-1,5) for k in rows[0] if k!='arm'}
    for k in ['target_bin','residual_bin','target_phi']: assert np.all(a[k]==a[k][:,:1])
    for k in ['match','residual_match']:
        assert np.all((a[k]>=0)&(a[k]<=1.000001))
    for key,code in [('target_hit',1),('residual_hit',2)]:
        group='target' if code==1 else 'residual'
        phase='match' if code==1 else 'residual_match'
        a[key]=(mode>=code)&(np.abs(a['bin']-a[group+'_bin'])<=2)&(a[phase]>=.5)
        a[group+'_coherent']=(mode>=code)&(a[phase]>=.5)
    assert not np.any(a['target_hit']&a['residual_hit'])
    assert not np.any((a['first_half_match_eval']==-1)&a['target_hit'])
    return a
summary=[]
paired=[]
for prefix in ['short','long']:
    for mode in range(3):
        a=read(prefix,mode)
        n=len(a['score'])
        for i,arm in enumerate('ABCDE'):
            count=lambda v:int(np.count_nonzero(v[:,i]))
            t=a['target_hit']
            h=a['first_half_match_score15']
            b=int(a['budget'][0,i])
            row=dict(mode=mode,budget=b,arm=arm,pairs=n,target_hits=count(t),target_coherent=count(a['target_coherent']),
                     target_hits_15=count(t&(a['score']>=15)),residual_hits=count(a['residual_hit']),
                     residual_coherent=count(a['residual_coherent']),any_peak_15=count(a['score']>=15),
                     target_ever=count(a['first_half_match_eval']>0),target_ever_15=count(h>0),
                     mean_cost_15_capped=round(float(np.mean(np.where(h[:,i]>0,h[:,i],b))),2) if mode else '',
                     median_peak=float(np.median(a['score'][:,i])),median_match=float(np.median(a['match'][:,i])) if mode else '')
            summary.append(row)
            print(prefix,mode,arm,'hit',row['target_hits'],'coh',row['target_coherent'],'hit15',row['target_hits_15'],
                  'resid',row['residual_hits'],'cohRes',row['residual_coherent'],'>15',row['any_peak_15'],
                  'ever',row['target_ever'],'ever15',row['target_ever_15'],'medpeak',round(row['median_peak'],2))
        for left,right in ['BA','CA','DC','ED','EA','DA']:
            i,j=map('ABCDE'.index,(left,right))
            label='target_hits' if mode else 'noise_over_15'
            z=a['target_hit'] if mode else a['score']>=15
            gains=int(np.count_nonzero(z[:,i]&~z[:,j]))
            losses=int(np.count_nonzero(z[:,j]&~z[:,i]))
            k=gains+losses
            pval=min(1.,2*sum(math.comb(k,u) for u in range(min(gains,losses)+1))/2**k)
            paired.append(dict(mode=mode,budget=b,comparison=left+'-'+right,event=label,
                               gained=gains,lost=losses,same=n-k,difference_pp=100*(gains-losses)/n,
                               exact_two_sided_unadjusted=pval,
                               median_peak_delta=float(np.median(a['score'][:,i]-a['score'][:,j]))))
save('simulation_summary.csv',summary)
save('simulation_pairs.csv',paired)
