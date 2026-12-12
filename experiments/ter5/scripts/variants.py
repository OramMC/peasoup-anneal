"""Experiment only. The original per-observation v1 tables are never rewritten."""
from pathlib import Path
import csv,math
p=Path(__file__).resolve().parents[1]; inp=p/'inputs'
add={'I':6,'M':2,'W':2,'E':2,'ae':2}
summary=[]
for row in csv.DictReader(open(inp/'observations.tsv'),delimiter='\t'):
    key=row['id']
    d=inp/key
    data=list(csv.DictReader(open(d/'v1.csv')))
    rows=[s.split() for s in open(d/'v1.txt') if not s.startswith('#')]
    assert len(data)==len(rows)==49
    for tag in ['I4','Iw','Aw','Nw','Cw','trialS','trialL']:
        long=tag!='trialS'
        shift=math.tau*(3/21600 if long else .25/5400)
        lines=[]
        for source,b in zip(data,rows):
            assert b[-1]==source['name']
            name=b[-1].split('2446')[-1]
            f=float(b[0]); w=float(b[1]);h=int(b[2].split('=')[1])
            phys=float(source['orbit_half_width_hz'] or 0)
            bound=(f+phys)*shift+phys+.002
            nw,nh=w,h
            if tag.startswith('trial'):
                nh=add.get(name,h)
                nw=max(w,bound)
            if tag=='I4' and name=='I':nh=4
            if tag==name+'w':nw=max(w,bound)
            assert nh>=h and nw>=w
            line=f'{f:.9f} {nw:.9f} harmonics={nh} # {b[-1]}'
            lines.append(line)
            if nw>w or nh!=h:
                summary.append(dict(id=key,variant=tag,source=name,old_width=w,new_width=round(nw,9),old_h=h,new_h=nh))
        (d/(tag+'.txt')).write_text('\n'.join(lines)+'\n')
        if not tag.startswith('trial'):
            assert sum(l!=' '.join(t) for l,t in zip(lines,rows))==1
with open(inp/'changes.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
def job(f,k,d,m,seed=20261231,g=128):
    print(k,d,m,seed,32,g,2,sep='\t',file=f)
with open(inp/'test.tsv','w') as f:
    for k,d,m in [('I13','short','I4'),('I13','long','Iw'),('C13','long','Cw'),('N21','long','Nw'),('P21','long','Aw')]:
        job(f,k,d,m)
    for k in ['C13','I13','N21','A21','P21','ae13','at13']:
        job(f,k,'long','trialL')
    for k in ['I13','ae13']:
        job(f,k,'short','trialS')
with open(inp/'check.tsv','w') as f:
    for k,d in [('I21','long'),('N30','long'),('ae30','short'),('P13','long')]:
        for m in ['v1','trialS' if d=='short' else 'trialL']:job(f,k,d,m,20270101,64)
