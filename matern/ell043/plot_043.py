"""Render the Matérn experiment at ell=0.43 using the paper figure style."""
from pathlib import Path
import os,json,hashlib
DATA = Path(__file__).resolve().parent / 'results'

import argparse
_parser=argparse.ArgumentParser(description='Regenerate this experiment display from saved results only.')
_parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'figures')
_args=_parser.parse_args()
OUTPUT=_args.output.resolve()
OUTPUT.mkdir(parents=True,exist_ok=True)
import tempfile
cache = tempfile.TemporaryDirectory(prefix='matern043-')
os.environ['MPLCONFIGDIR'] = cache.name
os.environ['XDG_CACHE_HOME'] = cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator,NullFormatter
LABELS={'iid':'Uniform iid','RP':'Continuous RPCholesky','PG4096':r'$P$-greedy, $M=4096$',
        'PG8192':r'$P$-greedy, $M=8192$'}
STYLE={'iid':('#b56d13','x','--'),'RP':('#0077a8','o','-'),'PG4096':('#a36c8b','d','--'),'PG8192':('#378761','^',':')}
COUNTS=[128,256,512,1024]

def main():
    for name,digest in json.loads((DATA/'SHA256.json').read_text()).items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest,name
    protocol=json.loads((DATA/'runs/PROTOCOL.json').read_text())
    assert protocol['counts']==COUNTS and protocol['ell']==0.43
    rows=json.loads((DATA/'runs/rows.json').read_text())
    stats=[s for s in json.loads((DATA/'runs/SUMMARY.json').read_text()) if s['target']=='oscillatory']
    assert len(stats)==16 and all(s['count']==40 for s in stats)
    lookup={(s['method'],s['n']):s for s in stats}
    import numpy as np
    assert len(rows)==640 and all(r['status']=='completed' for r in rows)
    for s in stats:
        group=[r for r in rows if r['method']==s['method'] and r['n']==s['n']]
        assert len(group)==40
        assert s['time_s']==np.median([r['construction_s'] for r in group])
        assert s['error']==np.median([r['error'] for r in group])
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':11.5,'axes.labelsize':12,
        'legend.fontsize':10.2,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'dejavuserif'})
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.85))
    for method,(color,marker,ls) in STYLE.items():
        group=[lookup[method,n] for n in COUNTS]
        kwargs=dict(color=color,marker=marker,ls=ls,lw=1.9,ms=5.0,label=LABELS[method])
        for ax,median_key,quartile_key in [
                (axes[0],'error','error_quartiles'),
                (axes[1],'time_s','time_quartiles')]:
            if ax is axes[0]:
                lower=[s[quartile_key][0] for s in group]
                upper=[s[quartile_key][1] for s in group]
                ax.fill_between(COUNTS,lower,upper,color=color,alpha=.35,lw=0,zorder=1)
                ax.plot(COUNTS,lower,color=color,alpha=.4,lw=.35,zorder=2)
                ax.plot(COUNTS,upper,color=color,alpha=.4,lw=.35,zorder=2)
            ax.plot(COUNTS,[s[median_key] for s in group],zorder=3,**kwargs)
    for ax in axes:
        ax.set(xscale='log',yscale='log',xlabel=r'Node count $n$');ax.grid(alpha=.18,which='major')
        ax.set_xticks(COUNTS,labels=[str(n) for n in COUNTS]);ax.xaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set(title='(a)',ylabel=r'$\widehat E_{\mathrm{rel},N}(X_n)$')
    axes[1].set(title='(b)',ylabel='Total construction time (s)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.52,1.02),columnspacing=1.8,handlelength=2.5)
    fig.subplots_adjust(left=.095,right=.99,bottom=.18,top=.76,wspace=.35)
    figure_hashes={}
    for ext in ['pdf','png']:
        path=OUTPUT/f'matern_043.{ext}'
        metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None
        fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.05,metadata=metadata)
        figure_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    report = dict(ell=protocol['ell'], node_counts=COUNTS, methods=list(STYLE),
                  repetitions=protocol['repetitions'], figure_sha256=figure_hashes,
                  source='results/runs/rows.json', error_quartiles=True)
    (OUTPUT/'DISPLAY.json').write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
