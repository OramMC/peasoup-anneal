"""Summarize frequency selection and sensitivity to the score cut, without rerunning Peasoup."""
import csv
from statistics import median
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'reports'
def read(key):
    with (p/(key+'.csv')).open() as fp: return list(csv.DictReader(fp))
def write(key,values):
    with (p/(key+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=values[0].keys())
        w.writeheader();w.writerows(values)
allrows=read('bands')
top=read('bands_candidates')
table=[]
for cutoff in [9.,9.5,10.]:
    for s in ['ae','at','pooled']:
        for a in 'ACEFG':
            use=lambda r:r['arm']==a and (s=='pooled' or s==r['source'])
            rows=[r for r in allrows if use(r)]
            section=[r for r in top if use(r) and r['stage']=='8000' and float(r['score'])>=cutoff]
            def n(k,f_only):
                return len({(r['source'],r['seed']) for r in section if int(r['rank'])<=k and int(r['compatible_h']) in ([1] if f_only else [1,2,3])})
            if cutoff==9.:
                assert n(8,True)==sum(int(r['final_f_rank_ge9'])>0 for r in rows)
                assert n(8,False)==sum(int(r['final_rank_ge9'])>0 for r in rows)
            data=dict(cutoff=cutoff,source=s,arm=a,runs=len(rows),first_f=n(1,True),first_h=n(1,False),
                      top4_f=n(4,True),top4_h=n(4,False),top8_f=n(8,True),top8_h=n(8,False),
                      seconds=median(float(m['seconds']) for m in rows),templates_s=median(float(m['rate']) for m in rows))
            table.append(data)
            if s=='pooled':print(cutoff,a,'first',data['first_f'],'top4 f/h',data['top4_f'],data['top4_h'],'top8 f/h',data['top8_f'],data['top8_h'])
write('bands_summary',table)
clusters=read('bands_groups')
summary=[]
for arm in ['F','G']:
    for valid in [True,False]:
        group=[g for g in clusters if (int(g['compatible_h'])>0)==valid]
        inc=[float(g['best_'+arm+'_in_window'])-float(g['initial']) for g in group]
        summary.append(dict(arm=arm,compatible=int(valid),count=len(inc),improved=sum(d>0 for d in inc),median_gain=median(inc)))
write('bands_refinement',summary)
