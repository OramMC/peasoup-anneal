"""Independent noise calibration for one or up to eight different frequency peaks."""
import math,csv
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'reports'
def rows(stem):
    with (p/(stem+'.csv')).open() as f: return list(csv.DictReader(f))
def subset(k,arm,count):
    r=[a for a in rows(k) if a['arm']==arm]
    assert len(r)==count
    return r
def save(stem,table):
    with (p/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
def exact(a,b):
    g=int(np.sum(a&~b));l=int(np.sum(~a&b));k=g+l
    return g,l,min(1.,2*sum(math.comb(k,j) for j in range(min(g,l)+1))/2**k)
out=[];pairs=[]
for pre in ['short','long']:
    flags={}
    for arm in 'ABCDE':
        calib=subset(f'rank_{pre}_0',arm,128)
        test=subset(f'{pre}_0',arm,64)
        assert [int(r['rep']) for r in calib]==list(range(1000,1128))
        assert [int(r['rep']) for r in test]==list(range(64))
        th=sorted(float(r['score']) for r in calib)[122]
        fc=sum(float(r['score'])>th for r in test)
        for mode in [1,2]:
            raw=subset(f'{pre}_{mode}',arm,64)
            ranked=subset(f'rank_{pre}_{mode}',arm,64)
            for r,t in zip(raw,ranked):
                for key in r:
                    if key!='seconds':
                        assert r[key]==t[key],(pre,arm,mode,r['rep'],key)
            rank=np.array([int(r['rank_true_top8']) for r in ranked])
            power=np.array([float(r['true_power_top8']) for r in ranked])
            hit1=rank==1
            hit8=rank>0
            assert (hit1==np.array([abs(float(r['bin'])-float(r['target_bin']))<=2 and float(r['match'])>=.5 for r in raw])).all()
            h1=hit1 & (power>th)
            h8=hit8 & (power>th)
            budget=int(raw[0]['budget'])
            flags[arm,mode,1]=h1;flags[arm,mode,8]=h8
            out.append(dict(mode=mode,budget=budget,arm=arm,reps=len(raw),threshold=th,noise_trials=len(test),
                       noise_gt=fc,first=int(hit1.sum()),top8=int(hit8.sum()),first_gt=int(h1.sum()),top8_gt=int(h8.sum()),
                       added_gt=int(h8.sum()-h1.sum())))
            print(pre,mode,arm,round(th,3),'noise',fc,'raw',hit1.sum(),hit8.sum(),'cut',h1.sum(),h8.sum())
    for mode in [1,2]:
        for k in [1,8]:
            for left,right in ['BA','CA','DC','ED','EA','DA']:
                g,l,pval=exact(flags[left,mode,k],flags[right,mode,k])
                pairs.append(dict(mode=mode,budget=budget,rank_limit=k,arms=left+'-'+right,gains=g,losses=l,diff_pp=100*(g-l)/64,
                                  exact_two_sided_unadjusted=pval))
save('rank_summary',out)
save('rank_pairs',pairs)
