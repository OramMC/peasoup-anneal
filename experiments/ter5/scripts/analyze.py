"""Recheck metadata, all per-template peaks, occupied spectral intervals and separated candidates."""
import csv, gzip, hashlib, sys, math
from pathlib import Path
import numpy as np
from xml.etree import ElementTree as ET
from overview import read_overview
p=Path(__file__).resolve().parents[1]
def read(path,sep=','):
    with path.open() as fp:return list(csv.DictReader(fp,delimiter=sep))
obs={v['id']:v for v in read(p/'inputs/observations.tsv','\t')}
def save(name,rows):
    with (p/'reports'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def maskdata(d,tag):
    ref={r['name']:r for r in read(d/'v1.csv')}
    pairs=[]
    for r in (d/(tag+'.txt')).read_text().splitlines():
        if r.startswith('#'):continue
        f,w,h,_,name=r.split()
        v=ref[name]
        pairs.append((name.split('2446')[-1],float(f),float(w),int(h.split('=')[1]),float(v['orbit_half_width_hz'] or 0),float(v['dm'])))
    assert len({x[0] for x in pairs})==len(pairs)==49
    return pairs
def intervals(sources,nh,bin0):
    fold=2**nh
    bw=bin0/fold
    m,M=math.ceil(1/bw),min(2**24,math.floor(1000/bw))
    spans=[]
    for name,f,w,H,_,_ in sources:
        for h in range(1,H+1):
            for k in range(1,fold+1):
                pad=0 if k==fold else .5*bin0
                a=max(m,math.ceil((h*(f-w)-pad)/k/bw))
                b=min(M,math.floor((h*(f+w)+pad)/k/bw))
                if a<=b:spans.append((a,b))
    merged=[]
    for a,b in sorted(spans):
        if not merged or a>merged[-1][1]+1:merged.append([a,b])
        else: merged[-1][1]=max(b,merged[-1][1])
    return m,M,np.array(merged).ravel()+np.tile([0,1],len(merged)),sum(b-a+1 for a,b in merged)/(M-m+1)
def audit(freq,nh,sources,bin0):
    stats=[]
    for level in range(3):
        f=freq[nh==level]
        m,M,edges,fraction=intervals(sources,level,bin0)
        width=bin0/2**level
        i=np.rint(f/width).astype(int)
        valid=np.zeros(len(f),dtype=int)
        for x in [i-1,i,i+1]:
            found=(np.float32(x*width).astype(float)==f)&(x>=m)&(x<=M)
            valid+=found&((np.searchsorted(edges,x,side='right')%2)==0)
        assert (valid>0).all(),(level,len(f),np.sum(valid==0),f[valid==0][:3])
        stats.append(round(100*fraction,4))
    return stats
def match(v,sources,T):
    n,x,ph,score,f,nh=v[:6];nh=int(nh)
    angles=[-ph,n*T-ph]+[k*math.pi for k in range(math.ceil(-ph/math.pi),1+math.floor((n*T-ph)/math.pi))]
    vel=[n*x*math.cos(a) for a in angles]; lo,hi=min(vel),max(vel)
    mean=x*(math.sin(n*T-ph)+math.sin(ph))/T
    matches=[]
    for name,c,w,H,phys,dm in sources:
        for k in range(1,2**nh+1):
            h=round(f*k/c)
            if not (1<=h<=16 and h*c<=.5*2**25/T):continue
            if math.gcd(h,k)>1:continue
            df=f*k/h-c
            low=(c-phys)*(1+lo)-c-.002
            high=(c+phys)*(1+hi)-c+.002
            if low<=df<=high or (h>H and abs(df)<=w):
                matches.append((abs(df-c*mean),name,h,k,df,w,H,dm,c,low,high))
    matches.sort()
    if not matches:return dict(source='',h='',k='',offset_hz='',width_hz='',v1_or_current_edge_gap_hz='',kind='unmatched',all_possible='',mean_corrected_offset_hz='',min_predicted_hz='',max_predicted_hz='')
    _,name,h,k,df,w,H,dm,c,low,high=matches[0]
    return dict(source=name,h=h,k=k,offset_hz=df*h/k,width_hz=w*h/k,v1_or_current_edge_gap_hz=(abs(df)-w)*h/k,
                kind='outside' if h<=H else 'higher',all_possible=' '.join(t[1]+'*'+str(t[2])+'/'+str(t[3]) for t in matches),
                mean_corrected_offset_hz=f*k/h/(1+mean)-c,min_predicted_hz=(c+low)*h/k,max_predicted_hz=(c+high)*h/k)
def load(folder):
    with gzip.open(folder/'anneal_trace.csv.gz','rt') as f:
        a=np.loadtxt(f,skiprows=1,delimiter=',')
    assert a.shape[1]==22 and np.isfinite(a).all()
    return a
def analyze(d):
    key,domain,tag,seed,counts,gens,levels=d.name.split('_')
    r=obs[key]; inp=p/'inputs'/key
    meta=read_overview(d/'overview.xml')
    tree=ET.parse(d/'overview.xml')
    assert meta['fft_size']==2**25 and meta['score_only']==meta['dm_trials']==1 and abs(meta['dm']-float(r['dm']))<.0001
    assert (meta['frequency_min_hz'],meta['frequency_max_hz'],meta['n_harmonic_levels'])==(1,1000,2)
    get=tree.findtext
    assert get('header_parameters/telescope_id')=='64' and get('header_parameters/barycentric')=='0'
    assert get('search_parameters/infilename')==r['path'] and abs(float(get('header_parameters/tstart'))-float(r['mjd']))<1e-7
    assert get('segment_parameters/segment_start_sample')=='0' and int(get('segment_parameters/segment_nsamples'))==2**25
    assert get('search_parameters/anneal_seed')==seed and get('search_parameters/anneal_chains')==counts and int(get('search_parameters/anneal_iterations'))+1==int(gens)
    T=2**25*float(get('header_parameters/tsamp'))
    assert abs(T-float(r['seconds']))<1e-6
    assert hashlib.sha256((inp/(tag+'.txt')).read_bytes()).hexdigest()==(d/'mask.sha256').read_text().split()[0]
    assert 'all done' in (d/'peasoup.log').read_text()
    table=maskdata(inp,tag)
    nt,nc=int(gens),int(counts)
    a=load(d)
    assert len(a)==nc*nt and np.array_equal(a[:,0],np.arange(nc*nt)//nc) and np.array_equal(a[:,1],np.arange(nc*nt)%nc)
    assert np.all(np.isin(a[:,7],[0,1,2]))
    best=a[a[:,5].argmax()]
    v=read(d/'anneal_global_best.csv')[0]
    np.testing.assert_array_equal([float(v[k]) for k in ('n','a1','phi','snr','frequency','nh')],best[2:8])
    chains=read(d/'anneal_best.csv')
    np.testing.assert_array_equal([float(c['snr']) for c in chains],a[:,5].reshape(nt,nc).max(axis=0))
    ranges=(inp/(domain+'.txt')).read_text().split()
    for j,lo,hi in [(2,ranges[1],ranges[3]),(3,ranges[5],ranges[7]),(4,0,2*math.pi)]:
        assert a[:,j].min()>=float(lo) and a[:,j].max()<=float(hi)
    if tag!='v1':
        other,=(p/'runs').glob('*/'+d.name.replace('_'+tag+'_','_v1_')+'/anneal_trace.csv.gz')
        old=load(other.parent)
        np.testing.assert_array_equal(a[:nc,2:5],old[:nc,2:5])
    frequencies=a[:,6]
    frac=audit(frequencies,a[:,7],table,float(np.float32(1/float(np.float32(T)))))
    flags=dict(job=d.parent.name,key=key,space=domain,mask=tag,seed=seed,DM=r['dm'])
    group=[]
    for j in np.argsort(-a[:,5],kind='stable'):
        item=a[j]
        if any(abs(item[6]-s['f_hz'])<=.010 for s in group):continue
        near=(abs(frequencies-item[6])<=.010)&(a[:,5]>=9)
        group.append(dict(**flags,rank=len(group)+1,f_hz=item[6],snr=item[5],nh=int(item[7]),**match(item[2:8],table,T),
              chain=int(item[1]),generation=int(item[0]),n=item[2],pb_min=2*np.pi/item[2]/60,x=item[3],phi=item[4],
              proposals_ge9=int(near.sum()),walkers_ge9=len(np.unique(a[near,1]))))
        if len(group)==12:break
    secs=sum(float(b['elapsed_seconds']) for b in read(d/'anneal_generation_times.csv'))
    summary=dict(**group[0],num_templates=len(a),mask_pct_1=frac[0],mask_pct_2=frac[1],mask_pct_4=frac[2],score_seconds=secs,rate=len(a)/secs,wall=meta['peasoup_total_seconds'])
    return summary,group
if __name__=='__main__':
    data=[];groups=[]
    for d in sorted((p/'runs').glob('*/*/anneal_trace.csv.gz')):
        r,g=analyze(d.parent)
        data.append(r);groups+=g
        print(r['key'],r['space'],r['mask'],round(r['f_hz'],5),round(r['snr'],3),r['all_possible'],round(r['v1_or_current_edge_gap_hz'],6) if r['source'] else '-')
    save('winners',data);save('separated',groups)
