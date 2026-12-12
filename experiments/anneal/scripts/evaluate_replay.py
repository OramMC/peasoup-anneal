"""Compare window choices at identical templates selected after the search. No additional trials are counted."""
import csv
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]
out=root/'reports'
def load(path):
    with path.open() as f:return list(csv.DictReader(f))
ref={(t['case'],t['seed'],t['arm']):t for t in load(out/'real_rows.csv')}
results=[]
for view in ('ae','ae_open','ae_all','ae_I4'):
    path,=(root/'runs').glob('*/fixed_'+view+'/replay.csv')
    assert 'all done' in (path.parent/'peasoup.log').read_text()
    data=load(path)
    assert len(data)==len(set((r['from_case'],r['seed'],r['arm']) for r in data))==45
    for r in data:
        k=(r['from_case'],r['seed'],r['arm'])
        orig=ref[k]
        assert all(float(r[t])==float(orig[t]) for t in ('n','x','phi'))
        same=all(float(r[t])==float(orig[t]) for t in ('snr','f','nh'))
        if view==k[0]:assert same
        f=float(r['f'])
        f0=float(orig['center_hz'])
        m=next((n for n in (1,2,3) if abs(f/n-f0)<=.01),0)
        band='ae_'+str(m)+'f' if m else ('I_4f_window' if abs(f-4*104.500396595)<=.16 else 'other')
        results.append(dict(view=view,**r,original_snr=orig['snr'],original_f=orig['f'],original_nh=orig['nh'],
                  same_peak=int(same),compatible_band=band,snr_ge9=int(float(r['snr'])>=9)))
for origin in ('ae','ae_open','ae_I4'):
    for view in ('ae','ae_open','ae_all','ae_I4'):
        part=[t for t in results if t['from_case']==origin and t['view']==view]
        print(origin,view,'same',sum(t['same_peak'] for t in part),dict(Counter(t['compatible_band'] for t in part)),
              '>=9',sum(t['snr_ge9'] for t in part))
with (out/'fixed_replay.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
