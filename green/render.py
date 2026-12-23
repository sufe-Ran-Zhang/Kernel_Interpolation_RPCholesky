"""Render Figure 1 and its numerical macros from the verified fresh 100-path run."""
from pathlib import Path
import os
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / 'results'

import argparse
_parser=argparse.ArgumentParser(description='Regenerate this experiment display from saved results only.')
_parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'figures')
_args=_parser.parse_args()
OUTPUT=_args.output.resolve()
OUTPUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/mpl-cache'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

QUANTILE_PROBABILITIES = [.25, .5, .75]


def make_figure():
    path = DATA / 'results.npz'
    checks = json.loads((DATA / 'VERIFY.json').read_text())
    assert checks['passed'] and checks['data_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        assert float(data['alpha']) == 1.0
        assert int(data['repetitions']) == 100 and int(data['nmax']) == 2048
        n = data['n']
        rpc, iid, greedy = data['rpc'], data['iid'], data['greedy']
    assert rpc.shape == iid.shape == (100, len(n))
    benchmark = 1 / np.sqrt(1 + (np.pi * n)**2)
    style = {'font.family': 'DejaVu Sans', 'font.size': 9,
             'axes.titlesize': 10, 'legend.fontsize': 8, 'pdf.fonttype': 42,
             'axes.spines.top': False, 'axes.spines.right': False,
             'lines.linewidth': 1.6, 'savefig.bbox': 'tight'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), layout='constrained')
        for axis, divisor in zip(axes, (np.ones_like(benchmark), benchmark)):
            for values, label, color, line in (
                    (rpc, 'Continuous RPCholesky', '#0072B2', '-'),
                    (iid, 'Uniform iid', '#777777', '--')):
                lo, med, hi = np.quantile(values / divisor, QUANTILE_PROBABILITIES, axis=0, method='linear')
                axis.plot(n, med, line, color=color, label=label)
                if axis is axes[1]:
                    axis.fill_between(n, lo, hi, color=color, alpha=.25 if label == 'Continuous RPCholesky' else .13, linewidth=0)
            axis.plot(n, greedy / divisor, '-.', color='#009E73', label='Exact P-greedy')
            axis.set_xscale('log')
            axis.set_xlabel('Nodes n')
            axis.grid(alpha=.15)
        axes[0].plot(n, benchmark, ':', color='black', label=r'$\sqrt{\lambda_{n+1}}$')
        axes[0].set(yscale='log', ylabel=r'$e_2(X)$',
                    title='(a)')
        axes[0].legend(loc='lower left')
        axes[1].set(ylabel=r'$e_2(X)/\sqrt{\lambda_{n+1}}$',
                    title='(b)')
        axes[1].legend()
    summary = dict(repetitions=100, nmax=2048, n=n.tolist(),
                   data_sha256=checks['data_sha256'], quantile_method='linear',
                   quantile_probabilities=QUANTILE_PROBABILITIES,
                   percentile_band_panels=['b'],
                   benchmark=benchmark.tolist(), greedy=greedy.tolist(),
                   rpc_error_quantiles=np.quantile(rpc, QUANTILE_PROBABILITIES, axis=0, method='linear').tolist(),
                   iid_error_quantiles=np.quantile(iid, QUANTILE_PROBABILITIES, axis=0, method='linear').tolist(),
                   initial_rpc_ratio=float(np.median(rpc[:, 0])/benchmark[0]),
                   initial_iid_ratio=float(np.median(iid[:, 0])/benchmark[0]),
                   final_rpc_ratio=float(np.median(rpc[:, -1])/benchmark[-1]),
                   final_iid_ratio=float(np.median(iid[:, -1])/benchmark[-1]))
    return fig, summary


def main():
    fig, summary = make_figure()
    output = OUTPUT
    with plt.rc_context({'pdf.fonttype': 42}):
        fig.savefig(output / 'neumann_accuracy.pdf', bbox_inches='tight',
                    metadata={'CreationDate': None})
        fig.savefig(output / 'neumann_accuracy.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    summary['figure_sha256'] = {
        f'figures/neumann_accuracy.{ext}': hashlib.sha256(
            (output / f'neumann_accuracy.{ext}').read_bytes()).hexdigest()
        for ext in ('pdf', 'png')}
    (OUTPUT / 'DISPLAY.json').write_text(
        json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    names = [('NeumannRPCInitial','initial_rpc_ratio'),('NeumannIIDInitial','initial_iid_ratio'),
             ('NeumannRPCFinal','final_rpc_ratio'),('NeumannIIDFinal','final_iid_ratio')]
    (OUTPUT/'macros.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+f'{summary[key]:.2f}'+'}\n' for name,key in names),encoding='utf8')



if __name__ == '__main__':
    main()
