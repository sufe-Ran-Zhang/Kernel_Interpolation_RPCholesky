"""Regenerate Figure 3 and Table 2 from the shared-backend timing experiment."""
import os
import json
import hashlib
from pathlib import Path
def update_fragment(root,name,content):
    (OUTPUT/'table.tex').write_text(content,encoding='utf8')

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / 'results'

import argparse
_parser=argparse.ArgumentParser(description='Regenerate this experiment display from saved results only.')
_parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'figures')
_args=_parser.parse_args()
OUTPUT=_args.output.resolve()
OUTPUT.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp/mpl_gaussian_peak')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

LABELS = {'iid': 'Uniform iid', 'RP': 'Continuous RPCholesky',
          'PG2048': r'$P$-greedy, $M=2048$', 'PG4096': r'$P$-greedy, $M=4096$',
          'Gibbs10': 'CVS, 10 sweeps', 'Gibbs50': 'CVS, 50 sweeps'}
STYLE = {'iid': ('#b56d13', 'x', '--'), 'RP': ('#0077a8', 'o', '-'),
         'PG2048': ('#794ea0', 's', '-.'), 'Gibbs10': ('#38865d', '^', ':')}
COUNTS = [16, 24, 32, 48, 64]


def main():
    for name, digest in json.loads((DATA / 'SHA256.json').read_text()).items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    rows = json.loads((DATA / 'runs/rows.json').read_text())
    stats = [s for s in json.loads((DATA / 'SUMMARY.json').read_text()) if s['method'] in LABELS]
    protocol = json.loads((DATA / 'PROTOCOL.json').read_text())
    validation = json.loads((DATA / 'runs/VALIDATION.json').read_text())
    assert len(rows) == validation['status']['completed'] == 1200
    assert set(protocol['methods']) == set(LABELS)
    assert protocol['counts'] == COUNTS and protocol['repetitions'] == 40
    assert protocol['input_dimension'] == 3 and protocol['scramble'] is False
    assert all(r['status'] == 'completed' and not r['suspect'] for r in rows)
    lookup = {(r['method'], r['n']): r for r in stats}
    for method in LABELS:
        for n in COUNTS:
            group = [r for r in rows if (r['method'], r['n']) == (method, n)]
            assert len(group) == lookup[method, n]['completed'] == 40
            assert np.median([r['error'] for r in group]) == lookup[method, n]['error_median']
            assert np.median([r['construction_s'] for r in group]) == lookup[method, n]['construction_s_median']
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 11.5, 'axes.labelsize': 12, 'legend.fontsize': 10.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.85), gridspec_kw={'width_ratios': [1.05, 1]})
    g = np.linspace(-1.04, 1.04, 650)
    xx, yy = np.meshgrid(g, g)
    radius2 = xx**2 + yy**2
    mask = ((radius2 >= .9**2) & (radius2 <= 1)) | ((abs(xx) <= .5) & (abs(yy - (.625 * xx**2 - .5)) <= .035))
    for cx in [-.4, .4]:
        mask |= (xx - cx)**2 + (yy - .4)**2 <= .047**2
    values = np.exp(-(xx - .1)**2 - .5 * yy**2)
    im = axes[0].imshow(np.where(mask, values, np.nan), origin='lower',
                        extent=(-1.04, 1.04, -1.04, 1.04), cmap='viridis', vmin=.25, vmax=1,
                        interpolation='nearest')
    axes[0].set(xlabel=r'$x_1$', ylabel=r'$x_2$', title='(a)', aspect='equal')
    axes[0].set_xticks([-1, 0, 1]); axes[0].set_yticks([-1, 0, 1])
    cb = fig.colorbar(im, ax=axes[0], fraction=.045, pad=.025, ticks=[.25, .5, .75, 1])
    cb.ax.set_title(r'$f(x)$', fontsize=11, pad=8)
    legend_handles = []
    for method, (color, marker, ls) in STYLE.items():
        group = [lookup[method, n] for n in COUNTS]
        line, = axes[1].plot(COUNTS, [r['error_median'] for r in group], color=color,
                             marker=marker, ls=ls, lw=1.6, ms=4.5, zorder=3)
        legend_handles.append(line)
    axes[1].set(xscale='log', yscale='log', xlabel=r'Node count $n$',
                ylabel=r'$\widehat E_{\mathrm{rel},N}(X)$', title='(b)', ylim=(.001, 1.1))
    axes[1].set_xticks(COUNTS, labels=[str(n) for n in COUNTS])
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].grid(alpha=.18, which='major')
    fig.legend(legend_handles, [LABELS[m] for m in STYLE], loc='upper center', ncol=2,
                frameon=False, bbox_to_anchor=(.52, 1.02), columnspacing=1.8, handlelength=2.5)
    fig.subplots_adjust(left=.075, right=.99, bottom=.18, top=.72, wspace=.47)
    figure_hashes = {}
    for ext in ['pdf', 'png']:
        path = OUTPUT / f'smile_interpolation.{ext}'
        metadata = {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else None
        fig.savefig(path, dpi=240, bbox_inches='tight', pad_inches=.05, metadata=metadata)
        figure_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Median estimated relative $L^2$ errors and total construction times',
             r'for the Gaussian target \eqref{eq:smile-target} at $n=16,64$,',
             r'over $40$ independent repetitions.}',
             r'\label{tab:smile-cost}', r'\small', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{$n=16$} & \multicolumn{2}{c}{$n=64$} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
             r'Method & Error & Time (ms) & Error & Time (ms) \\', r'\midrule']
    for method, label in LABELS.items():
        fields = []
        for n in [16, 64]:
            r = lookup[method, n]
            fields.extend([f'{r["error_median"]:.4g}', f'{1000*r["construction_s_median"]:.4g}'])
        lines.append(label + ' & ' + ' & '.join(fields) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table}', '']
    update_fragment(ROOT, 'smile_cost_table.tex', '\n'.join(lines))
    audit = dict(source=DATA.relative_to(Path(__file__).resolve().parents[1]).as_posix(), records=1200, session_records=len(rows), target='gaussian_peak',
                 statistics=stats, figure_methods=list(STYLE), table_methods=list(LABELS),
                 figure_counts=COUNTS, table_counts=[16, 64], repetitions=40, algorithm=1,
                 figure_panel_b_statistic='empirical median', figure_panel_b_bands=False,
                 scramble=False, sobol_input_dimension=3, construction_source=protocol['construction_source'],
                 error_ratios={n: lookup['iid', n]['error_median'] / lookup['RP', n]['error_median'] for n in COUNTS},
                 figure_sha256=figure_hashes, source_manifest_verified=True,
                 integration_max_relative_change=max(r.get('refinement_change',0) for r in rows if r['method'] in LABELS))
    (OUTPUT / 'DISPLAY.json').write_text(json.dumps(audit, indent=2)+'\n')
    print('Figure 3 and Table 2 regenerated from 1200 saved Gaussian-peak constructions.')


if __name__ == '__main__':
    main()
