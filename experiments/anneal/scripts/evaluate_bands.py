"""Audit a held-out-seed experiment with proposals selected by frequency, on the original beams."""
from pathlib import Path
import csv,gzip
import numpy as np
from xml_overview import read_overview
base=Path(__file__).resolve().parents[1]
def load(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def save(stem,rows):
    with (base/'reports'/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def pick(x):
    ids=[]
    for i in np.argsort(-x[:,8],kind='stable'):
        if all(abs(x[i,9]-x[k,9])>.01 for k in ids):ids.append(i)
        if len(ids)==8:break
    return ids
cases={r['case']:r for r in load(base/'inputs/targets.csv')}
allrows=[];toprows=[];centers=[]
for source in ['ae','at']:
    folder,=(base/'runs').glob('*/bands_'+source)
    ov=read_overview(folder/'overview.xml')
    spec=cases[source]
    assert ov['dm_trials']==1 and abs(ov['dm']-float(spec['DM']))<1.e-4 and ov['fft_size']==16777216
    assert ov['frequency_min_hz']==1 and ov['frequency_max_hz']==1000 and ov['n_harmonic_levels']==2 and ov['score_only']==1
    assert 'all done' in (folder/'peasoup.log').read_text()
    conf=base/'inputs'/(source+'_open')
    mask=(conf/'mask.txt').read_text()
    assert mask==(base/'inputs'/source/'mask.txt').read_text() and len(mask.splitlines())==48
    assert 'harmonics=3 # J1748-2446I\n' in mask
    assert all('harmonics=' in line for line in mask.splitlines())
    f0=float(spec['center_hz'])
    def harmonic(freq):
        return next((h for h in (1,2,3) if abs(freq/h-f0)<=.010),0)
    with gzip.open(folder/'pilot_scores.csv.gz','rt') as f:
        assert next(f).strip().endswith('phi,snr,f,nh,accepted,T')
        data=np.array([[float(line[0]),ord(line[1])-65,*map(float,line[2:])] for line in csv.reader(f)]).reshape(15,8000,13)
    assert np.isfinite(data).all()
    results=load(folder/'pilot_results.csv')
    assert len(results)==len(data)
    for j,(r,x) in enumerate(zip(results,data)):
        a=r['arm'];seed=int(r['seed']);c=int(r['chains'])
        assert seed==20261220+j//5 and a=='ACEFG'[j%5] and int(r['budget'])==8000 and c==(16 if a=='A' else 32)
        assert np.all(x[:,0]==seed) and np.all(x[:,1]==ord(a)-65)
        assert np.all(x[:,2]==np.arange(8000)//c) and np.all(x[:,3]==np.arange(8000)%c)
        assert np.all((x[:,7]>=0)&(x[:,7]<2*np.pi))
        pb=2*np.pi/(60*x[:,5])
        assert np.all((pb>=float(spec['Pb_min'])-1.e-6)&(pb<=float(spec['Pb_max'])+1.e-6))
        assert np.all((x[:,6]>=float(spec['x_min'])-1.e-8)&(x[:,6]<=float(spec['x_max'])+1.e-8))
        assert x[:,9].min()>=1 and x[:,9].max()<=1000
        k=x[:,8].argmax()
        np.testing.assert_array_equal(x[k,5:11],[float(r[t]) for t in ('n','x','phi','snr','f','nh')])
        assert x[k,2]==int(r['g']) and x[k,3]==int(r['walker'])
        if a=='C':wide=x
        if a in 'EFG':
            np.testing.assert_array_equal(x[:4000,2:],wide[:4000,2:])
            assert np.all(x[:,12]==wide[:,12])
            assert np.all(x[4000:,4]==np.minimum(np.arange(4000)%32//3,8))
            glob=x[x[:,4]==8,2:]
            if a=='E':control=glob
            else:np.testing.assert_array_equal(glob,control)
        early=pick(x[:4000]);late=pick(x)
        assert len(early)==len(late)==8
        if a=='F':match=x
        if a=='G':
            np.testing.assert_array_equal(x[4000:4032,5:8],match[4000:4032,5:8])
            for group,start in enumerate(early):
                # Recreate group assignments from the score table, without using the truth.
                f=x[start,9]
                g=x[x[:,4]==group]
                q=match[match[:,4]==group]
                assert len(g)==len(q)==375
                assert np.abs(g[:,9]-f).max()<=.01015
                h=harmonic(f)
                inband=np.abs(q[:,9]-f)<=.01015
                best_f=max(x[start,8],q[inband,8].max(initial=-np.inf))
                best_g=max(x[start,8],g[:,8].max())
                centers.append(dict(source=source,seed=seed,group=group,seed_rank=group+1,seed_eval=start+1,
                    frequency=f,compatible_h=h,initial=x[start,8],free_in_window=int(inband.sum()),restricted_in_window=len(g),
                    best_F_in_window=best_f,best_G_in_window=best_g))
        state=dict(source=source,seed=seed,arm=a)
        def selected(ids,allow_h=True,cutoff=9.):
            return next((l for l,i in enumerate(ids,1) if x[i,8]>=cutoff and
                  harmonic(x[i,9]) in ([1,2,3] if allow_h else [1])),0)
        for stage,ids in [(4000,early),(8000,late)]:
            for rank,i in enumerate(ids,1):
                toprows.append(dict(**state,stage=stage,rank=rank,score=x[i,8],frequency=x[i,9],nh=int(x[i,10]),
                               compatible_h=harmonic(x[i,9]),eval_index=i+1,group=int(x[i,4]),n=x[i,5],x=x[i,6],phi=x[i,7]))
        hh=np.array([harmonic(v) for v in x[:,9]])
        def best(q,allow=True):
            keep=q & ((hh!=0) if allow else (hh==1))
            return x[keep,8].max() if keep.any() else ''
        allrows.append(dict(**state,top_snr=x[k,8],frequency=x[k,9],top_h=hh[k],
                initial_match_rank=selected(early,True,-np.inf),initial_rank_ge9=selected(early),
                final_f_rank_ge9=selected(late,False),final_rank_ge9=selected(late),
                best_first_half=best(np.arange(len(x))<4000),best_target=best(True),best_f=best(True,False),
                seconds=r['seconds'],rate=8000/float(r['seconds'])))
assert len(allrows)==30 and len(toprows)==480 and len(centers)==48
save('bands',allrows);save('bands_candidates',toprows);save('bands_groups',centers)
for source in ('ae','at'):
    for arm in 'ACEFG':
        rows=[t for t in allrows if t['source']==source and t['arm']==arm]
        count=lambda key:sum(r[key]>0 for r in rows)
        print(source,arm,'hits @1,8f,8any',count('top_h'),count('final_f_rank_ge9'),count('final_rank_ge9'),
              'peak near target',[round(float(r['best_target']),3) if r['best_target']!='' else '-' for r in rows],
              'rate',round(np.median([r['rate'] for r in rows]),1))
