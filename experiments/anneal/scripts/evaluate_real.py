"""Check experimental Peasoup logs and compare equal-budget trials. Does not use true f to optimize."""
from pathlib import Path
import csv
import gzip
import sys
import numpy as np
import xml.etree.ElementTree as ET
from xml_overview import read_overview as compare_overview

ROOT=Path(__file__).resolve().parents[1]
specs={t['case']:t for t in csv.DictReader((ROOT/'inputs/targets.csv').open())}
def read(f):
    with f.open(newline='') as stream: return list(csv.DictReader(stream))
def dump(name,rows):
    with (ROOT/'reports'/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def parity():
    for p in (ROOT/'runs').glob('*/release/anneal_trace.csv'):
        base=read(p)
        sample=[row for row in read(p.parents[1]/'smoke/pilot_scores.csv') if row['arm']=='A']
        assert len(base)==len(sample)==256
        for r,s in zip(base,sample):
            for field,original in zip(('g','walker','n','x','phi','snr','f','nh','accepted','T'),('generation','chain_id','proposal_n','proposal_a1','proposal_phi','proposal_snr','proposal_frequency','proposal_nh','accepted','temperature')):
                assert float(s[field])==float(r[original])
        print('old vs harness A equal',len(sample))
def evaluate(case,slot):
    d=specs[case]
    center=float(d['center_hz'])
    target=case not in ['side','ae_all']
    overview=compare_overview(slot/'overview.xml')
    assert overview['dm_trials']==1 and abs(overview['dm']-float(d['DM']))<1e-4
    assert overview['fft_size']==16777216 and overview['n_harmonic_levels']==2 and overview['score_only']==1
    for k,t in [('frequency_min_hz','min_hz'),('frequency_max_hz','max_hz')]:
        assert abs(overview[k]-float(d[t]))<.00005
    assert 'all done' in (slot/'peasoup.log').read_text()
    trace=slot/'pilot_scores.csv.gz'
    with gzip.open(trace,'rt') as f:
        r=csv.reader(f)
        assert next(r)==['seed','arm','g','walker','group','n','x','phi','snr','f','nh','accepted','T']
        raw=np.array([[float(line[0]),ord(line[1])-65,*[float(v) for v in line[2:]]] for line in r])
    assert np.isfinite(raw).all()
    results=read(slot/'pilot_results.csv')
    assert len(raw)==sum(int(t['budget']) for t in results)
    assert len(results)==15
    # Index by whole ratio of release/evaluation counts, not by elapsed wall time.
    off=0
    rows=[]
    shortlist=[]
    masks=(ROOT/'inputs'/case/'mask.txt').read_text().strip().splitlines()
    assert len(masks)==int(d['mask_count'])
    assert (sum(s.endswith(' J1748-2446ae') for s in masks)==1) == (case not in ('ae','ae_open','side','ae30','ae_I4'))
    for j,res in enumerate(results):
        seed=int(res['seed'])
        arm=res['arm']
        assert seed==20261212+j//5 and arm=='ABCDE'[j%5]
        chains=int(res['chains']);budget=int(res['budget'])
        assert budget==8000 and chains==(16 if arm in 'AB' else 32)
        v=raw[off:off+budget]
        off+=budget
        assert np.all(v[:,0]==seed) and np.all(v[:,1]==ord(arm)-65)
        assert np.all(v[:,2]==np.arange(budget)//chains) and np.all(v[:,3]==np.arange(budget)%chains)
        assert np.all((v[:,7]>=0)&(v[:,7]<2*np.pi))
        pb=2*np.pi/(60*v[:,5])
        assert np.all((pb>=float(d['Pb_min'])-1e-6)&(pb<=float(d['Pb_max'])+1e-6))
        assert np.all((v[:,6]>=float(d['x_min'])-1e-8)&(v[:,6]<=float(d['x_max'])+1e-8))
        assert np.all((v[:,9]>=float(d['min_hz'])-.0001)&(v[:,9]<=float(d['max_hz'])+.0001))
        if arm=='A': base=v
        if arm=='B': np.testing.assert_array_equal(base[:1600,2:],v[:1600,2:])
        if arm=='C': wide=v
        if arm in 'DE':
            np.testing.assert_array_equal(wide[:4000,2:],v[:4000,2:])
            assert np.sum(v[:,4]==8)==1000 and np.sum((v[:,4]>=0)&(v[:,4]<8))==3000
            if arm=='D': fixed=v
            if arm=='E':
                np.testing.assert_array_equal(fixed[:4032,2:],v[:4032,2:])
                np.testing.assert_array_equal(fixed[fixed[:,4]==8,2:],v[v[:,4]==8,2:])
        high=np.argmax(v[:,8])
        for col,k in enumerate(['n','x','phi','snr','f','nh'],5):
            assert np.isclose(float(res[k]),v[high,col],atol=1.e-6,rtol=1e-8),(case,arm,seed,k,v[high,col],res[k])
        assert v[high,2]==int(res['g']) and v[high,3]==int(res['walker'])
        near=np.abs(v[:,9]-center)<=.010
        qualifying=near & (v[:,8]>=9.)
        hits=np.flatnonzero(qualifying)
        # Descriptive follow-up list. No use of the reference f for ranking.
        kept=[]
        for k in np.argsort(-v[:,8],kind='stable'):
            if all(abs(v[k,9]-v[t,9])>.010 for t in kept):
                kept.append(k)
                if len(kept)==8:break
        for m,k in enumerate(kept,1):
            shortlist.append(dict(case=case,seed=seed,arm=arm,rank=m,f_hz=v[k,9],snr=v[k,8],nh=int(v[k,10]),n=v[k,5],x=v[k,6],phi=v[k,7],eval_index=int(k+1)))
        first=int(hits[0]+1) if len(hits) else -1
        rows.append(dict(case=case,job=slot.parent.name,**res,center_hz=center,delta_hz=v[high,9]-center,
                         frequency_aligned=int(near[high]) if target else '',top_hit=int(qualifying[high]) if target else '',
                         any_hit=int(bool(len(hits))) if target else '',first_hit_eval=first if target else '',
                         best_in_target=float(v[near,8].max()) if target and near.any() else '',
                         rank_in_top8=next((i for i,k in enumerate(kept,1) if qualifying[k]),-1) if target else '',
                         peak_above_9=int(v[high,8]>=9),mean_rate=budget/float(res['seconds']),
                         score_at_half=float(v[:budget//2,8].max()),group_at_peak=int(v[high,4]),
                         late_accepted_pct=100*v[budget//2+chains:,11].mean()))
    return rows,shortlist
parity()
data=[];short=[];tables=[]
for name in ('ae','at','N','side','ae_open','ae_all','ae_I4'):
    for d in sorted((ROOT/'runs').glob('*/'+name)):
        if not (d/'pilot_scores.csv.gz').exists():continue
        rows,top=evaluate(name,d)
        data+=rows
        short+=top
        for arm in 'ABCDE':
            part=[r for r in rows if r['arm']==arm]
            med=lambda k:np.median([float(r[k]) for r in part])
            total=lambda k:sum(int(r[k]) for r in part) if part[0][k]!='' else ''
            t=dict(case=name,arm=arm,seeds=len(part),median_snr=med('snr'),minimum_snr=min(float(r['snr']) for r in part),
                   maximum_snr=max(float(r['snr']) for r in part),median_f_hz=med('f'),hit_count=total('top_hit'),
                   near_count=total('frequency_aligned'),ever_count=total('any_hit'),peaks_ge9=total('peak_above_9'),
                   median_seconds=med('seconds'),median_templates_s=med('mean_rate'),median_late_accept_pct=med('late_accepted_pct'))
            tables.append(t)
        print(name,'median/3 hits',[(x['arm'],round(x['median_snr'],3),x['hit_count'],round(x['median_f_hz'],5)) for x in tables[-5:]])
dump('real_rows.csv',data)
dump('real_summary.csv',tables)
dump('real_top8.csv',short)
