"""Validate the catalog masks and summarize candidate proximity without assigning source identity."""
import csv
from pathlib import Path
from math import isclose
root=Path(__file__).resolve().parents[1]
masks={}
with (root/'inputs/targets.csv').open() as f:
    cases=list(csv.DictReader(f))
for case in cases:
    k=case['case']
    rows=[]
    for line in (root/'inputs'/k/'mask.txt').read_text().splitlines():
        freq,hw,h,_,name=line.split()
        rows.append((name,float(freq),float(hw),int(h.split('=')[1])))
    masks[k]=rows
    assert len(rows)==len(set(r[0] for r in rows))==int(case['mask_count'])
    assert rows==masks[k]
    if k not in ('side','ae_all'):
        assert 'J1748-2446'+case['archive_key'].split('_')[0] not in set(r[0] for r in rows)
assert masks['ae']==masks['ae_open']==masks['side']==masks['ae_all'][:-1]
assert masks['ae_I4']==[(s,f,w,4 if s=='J1748-2446I' else h) for s,f,w,h in masks['ae_open']]
assert next(h for s,f,w,h in masks['ae_open'] if s=='J1748-2446I')==3
def nearest(f,nh,m):
    return min((abs(f-c*h/j)-w*h/j,s,h,j,c*h/j,w*h/j)
               for s,c,w,H in m for h in range(1,H+1) for j in range(1,2**nh+1))
out=[]
for r in csv.DictReader((root/'reports/real_rows.csv').open()):
    s=r['case']
    delta,src,h,j,fc,hw=nearest(float(r['f']),int(r['nh']),masks[s])
    out.append(dict(case=s,seed=r['seed'],arm=r['arm'],peak_hz=r['f'],nh=r['nh'],closest_masked_source=src,
                    h=h,k=j,alias_hz=fc,halfwidth=hw,distance_outside_edge_hz=delta))
    assert delta > -0.0001, (s,delta)
with (root/'reports/mask_proximity.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(len(out),'winner checks; min nominal edge gap Hz',min(r['distance_outside_edge_hz'] for r in out))
