import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.style.use("paper")
from pathlib import Path
import csv
import numpy as np
from matplotlib.ticker import FixedLocator,FormatStrFormatter,NullLocator,LogLocator,NullFormatter
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
plt.rcParams.update({'savefig.bbox':None,'pdf.fonttype':42,'ps.fonttype':42})
with (p/'reports/winners.csv').open() as f:
    rows=list(csv.DictReader(f))
s={(t['key'],t['space'],t['mask']):float(t['snr']) for t in rows}
assert len(s)==len(rows)==45
groups=[['A21','C13','I13','N21','P21','ae13','at13'],['I21','N30','P13','ae30']]
fig,axes=plt.subplots(1,2,figsize=(7.1,4),layout='constrained')
styles=[('v1','Original (v1)','#D55E00','o'),('focus','Four sources adjusted','#009E73','^'),('trial','Full-table adjustment','#0072B2','s')]
for j,(ax,keys) in enumerate(zip(axes,groups)):
    ax.text(.03,.97,'(a)' if not j else '(b)',va='top',transform=ax.transAxes)
    ax.text(.55,.965,['First observations','Other epochs'][j],va='top',ha='center',transform=ax.transAxes)
    y=np.arange(len(keys))[::-1]
    for yy,key in zip(y,keys):
        space='short' if key=='ae30' else 'long'
        data=[]
        for i,(tag,label,color,sym) in enumerate(styles):
            if j and i==1:continue
            variant=tag if tag=='v1' else tag+space[0].upper()
            score=s[key,space,variant]
            data.append((score,yy+.145*(1-i)))
            ax.scatter(*data[-1],marker=sym,c=color,s=22,zorder=3,linewidths=.4,edgecolors='white')
        ax.plot(*zip(*data),color='#B2B2B2',lw=.75,zorder=1)
    ax.set_xscale('log')
    ax.set_xlim(7.5,106)
    ax.set_ylim(-.57,len(keys)-.04 if not j else len(keys)-.21)
    ax.set_yticks(y,[k[:-2]+' / '+k[-2:]+(' *' if k=='ae30' else '') for k in keys])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(FixedLocator([8,10,15,20,30,50,100]))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.xaxis.set_minor_locator(LogLocator(base=10,subs=(4,6,7,9)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Highest search S/N')
    ax.text(.53,.89,['4,096 templates','2,048 templates'][j],ha='center',va='top',transform=ax.transAxes,fontsize=8)
axes[0].set_ylabel('Beam / day in April 2025')
fig.legend(handles=[Line2D([],[],color=c,marker=m,ls='None',label=label,ms=4.7) for _,label,c,m in styles],loc='outside upper center',ncols=3)
fig.savefig(p/'mask_comparison.pdf')
fig.savefig(p/'mask_comparison.png',dpi=600)
plt.close(fig)
print(matplotlib.__version__,np.__version__)
