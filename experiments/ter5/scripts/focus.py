"""Ablation after the baseline. Change only A,C,N,I. No change to v1 files."""
from pathlib import Path
import csv
p=Path(__file__).resolve().parents[1]
inp=p/'inputs'
with (inp/'focus.tsv').open('w') as f:
    for row in csv.DictReader(open(inp/'observations.tsv'),delimiter='\t'):
        key=row['id']; d=inp/key
        for tag,space in [('S','short'),('L','long')]:
            a=[s for s in (d/'v1.txt').read_text().splitlines() if not s.startswith('#')]
            b=(d/('trial'+tag+'.txt')).read_text().splitlines()
            lines=[]
            for r,t in zip(a,b):
                assert r.split()[-1]==t.split()[-1]
                lines.append(t if r.split('2446')[-1] in ('A','C','N','I') else r)
            assert len(lines)==49
            (d/('focus'+tag+'.txt')).write_text('\n'.join(lines)+'\n')
            if (tag=='L' and key in ['I13','ae13','N21','P21','C13','A21','at13']) or (tag=='S' and key in ('I13','ae13')):
                print(key,space,'focus'+tag,20261231,32,128,2,sep='\t',file=f)
