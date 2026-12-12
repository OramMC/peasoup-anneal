from pathlib import Path
import csv, sys,subprocess,math
p=Path(__file__).resolve().parents[1]
inp=p/'inputs'
rows=list(csv.DictReader(open(inp/'manifest.tsv'),delimiter='\t'))
observations=['I13','ae13','N21','P21','C13','A21','at13','I21','P13','N30','ae30','at30']
with open(inp/'observations.tsv','w') as obs,open(inp/'base.tsv','w') as jobs:
    obs.write('id\tsource\tbeam\tpath\tmjd\ttsamp\tseconds\tdm\n')
    for ix,key in enumerate(observations):
        name='J1748-2446'+key[:-2]
        r,=[v for v in rows if v['source']==name and ('202504'+key[-2:]+'_') in v['beam']]
        assert int(r['samples'])-8192>2**25 and r['status']=='ready'
        t=2**25*float(r['tsamp'])
        d=inp/key
        d.mkdir(exist_ok=True)
        if not (d/'v1.txt').is_file():
            subprocess.run([sys.executable,str(p/'scripts/make_fixed_mask.py'),str(inp/'pulsar_list_Ter5.xlsx'),'--tstart-mjd',r['mjd'],'--fft-seconds',str(t),'--output',str(d/'v1.txt')],check=True)
        masks=list(csv.DictReader(open(d/'v1.csv')))
        assert len(masks)==49 and all(int(q['masked']) for q in masks)
        dm=next(v['dm'] for v in masks if v['name']==name)
        print(key,name,r['beam'],r['clean'],r['mjd'],r['tsamp'],t,dm,sep='\t',file=obs,flush=True)
        (d/'dm.txt').write_text(dm+'\n')
        (d/'input.txt').write_text(r['clean']+'\n')
        for tag,mn,mx,x,y in [('short',90.,360.,.001,.25),('long',360.,900.,.25,3.)]:
            args=['--anneal_n_min',math.tau/(mx*60),'--anneal_n_max',math.tau/(mn*60),'--anneal_a1_min',x,'--anneal_a1_max',y]
            (d/(tag+'.txt')).write_text(' '.join(map(str,args))+'\n')
            if ix<7:print(key,tag,'v1',20261231,32,128,2,sep='\t',file=jobs,flush=True)
