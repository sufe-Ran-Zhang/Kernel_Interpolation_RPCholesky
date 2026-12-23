"""Render the fresh common-core experiment with deterministic Sobol errors."""
from pathlib import Path
import os,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / 'results'

import argparse
_parser=argparse.ArgumentParser(description='Regenerate this experiment display from saved results only.')
_parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'figures')
_args=_parser.parse_args()
OUTPUT=_args.output.resolve()
OUTPUT.mkdir(parents=True,exist_ok=True)
CONSTRUCTIONS=DATA
os.environ['MPLCONFIGDIR']=str(ROOT/'tmp/mpl_genz_matern')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator,NullFormatter
def update_fragment(root,name,content):
    (OUTPUT/'table.tex').write_text(content,encoding='utf8')
LABELS={'iid':'Uniform iid','RP':'Continuous RPCholesky','PG4096':r'$P$-greedy, $M=4096$',
        'PG8192':r'$P$-greedy, $M=8192$'}
STYLE={'iid':('#b56d13','x','--'),'RP':('#0077a8','o','-'),'PG4096':('#a36c8b','d','--'),'PG8192':('#378761','^',':')}
COUNTS=[128,256,512,1024]

def main():
    for name,digest in json.loads((DATA/'SHA256.json').read_text()).items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest,name
    protocol=json.loads((DATA/'runs/PROTOCOL.json').read_text())
    assert protocol['counts']==COUNTS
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
    axes[0].set(title='(a)',ylabel=r'$\widehat E_{\mathrm{rel},N}(X)$')
    axes[1].set(title='(b)',ylabel='Total construction time (s)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.52,1.02),columnspacing=1.8,handlelength=2.5)
    fig.subplots_adjust(left=.095,right=.99,bottom=.18,top=.76,wspace=.35)
    figure_hashes={}
    for ext in ['pdf','png']:
        path=OUTPUT/f'polynomial_interpolation.{ext}'
        metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None
        fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.05,metadata=metadata)
        figure_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    lines=[r'\FloatBarrier',r'\begin{table}[!ht]',r'\centering',r'\caption{Median estimated relative $L^2$ errors and total construction times',
        r'for the Genz oscillatory target \eqref{eq:sobolev-target} at $n=128,1024$,',r'over $40$ independent repetitions.}',
        r'\label{tab:polynomial-cost}',r'\small',r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}',r'\toprule',r' & \multicolumn{2}{c}{$n=128$} & \multicolumn{2}{c}{$n=1024$} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r'Method & Error & Time (s) & Error & Time (s) \\',r'\midrule']
    for method,label in LABELS.items():
        a,b=(lookup[method,n] for n in [128,1024])
        lines.append(f'{label} & {a["error"]:.4g} & {a["time_s"]:.4g} & {b["error"]:.4g} & {b["time_s"]:.4g} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular*}',r'\end{table}',r'\FloatBarrier','']
    update_fragment(ROOT,'polynomial_cost_table.tex','\n'.join(lines))
    checks=dict(source=DATA.relative_to(Path(__file__).resolve().parents[1]).as_posix(),target='oscillatory',statistics=stats,
        construction_source=CONSTRUCTIONS.relative_to(Path(__file__).resolve().parents[1]).as_posix(),
        deterministic_sobol_errors=True,all_construction_times_measured_afresh=True,
        figure_methods=list(STYLE),table_methods=list(LABELS),figure_counts=COUNTS,table_counts=[128,1024],
        records=640,source_records=640,one_timing_session=True,
        percentile_band_panels=['a'],figure_sha256=figure_hashes)
    (OUTPUT/'DISPLAY.json').write_text(json.dumps(checks,indent=2))
    print('Regenerated local Figure 2 and Table 1 from 640 saved constructions; no timings or errors recomputed.')

if __name__=='__main__':main()
