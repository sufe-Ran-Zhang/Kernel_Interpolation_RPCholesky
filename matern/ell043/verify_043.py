"""Validate the 0.43 data and compare medians with the original Matérn run."""

from pathlib import Path
from collections import Counter
import json
import hashlib
import numpy as np
from run_043 import experiment, MaternKernel
from audit import verify

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check():
    protocol = read(OUT/'PROTOCOL.json')
    assert protocol == read(OUT/'runs/PROTOCOL.json')
    assert protocol['ell'] == 0.43 and protocol['name'] == 'matern'
    assert protocol['counts'] == [128, 256, 512, 1024]
    assert protocol['repetitions'] == 40 and protocol['primary_power'] == 15
    assert protocol['scramble'] is False and protocol['skipped_points'] == 0
    assert read(OUT/'TIMING_COMPLETE.json') == {'records': 640, 'failures': 0}
    assert all(t['num_threads'] == 1 for t in read(OUT/'ENVIRONMENT.json')['threadpools']
               if t['user_api'] == 'blas')
    src = experiment.ROOT.parent
    for name, digest in protocol['sources'].items():
        assert hashlib.sha256((src/name).read_bytes()).hexdigest() == digest, name
    original = read(experiment.ROOT/'results/PROTOCOL.json')
    assert original['ell'] == 0.4
    for key in ['methods', 'counts', 'seed_base', 'order_seed', 'repetitions',
                'primary_power', 'dimension', 'scramble', 'skipped_points']:
        assert protocol[key] == original[key], key
    experiment.CONFIG['ell'] = protocol['ell']
    experiment.MATRIX = MaternKernel(nu=2.5, length_scale=protocol['ell'])
    checks = verify('matern', replay=True, data=OUT)
    rows = read(OUT/'runs/rows.json')
    times = [json.loads(line) for line in (OUT/'runs/timings.jsonl').read_text().splitlines()]
    assert len(times) == len(rows) == 640
    assert len({(row['method'], row['n'], row['rep']) for row in rows}) == 640
    for i,(row,t) in enumerate(zip(rows,times)):
        assert row['order'] == i and all(row[k] == value for k,value in t.items())
        assert row['selection_s'] >= 0 and row['target_and_fit_s'] >= 0
        assert abs(row['selection_s'] + row['target_and_fit_s'] - row['construction_s']) < 1e-10
        assert row['nodal_residual'] < 1.e-8
        if row['method'] == 'RP':
            assert row['n'] <= row['candidates'] <= 1_000_000
        if row['method'].startswith('PG'):
            assert 0 < row['candidate_generation_s'] <= row['selection_s']
        assert ('refinement_change' in row) == (row['rep'] == 0)
    rp = {r['n']: r for r in read(experiment.ROOT/'results/SUMMARY.json')
          if r['method'] == 'RP'}
    stats = {(r['method'], r['n']): r for r in read(OUT/'SUMMARY.json')}
    for key,row in stats.items():
        assert row['completed'] == row['requested'] == 40
        assert row['flagged'] == 0
    refined = read(OUT/'runs/refinement_checks.json')
    assert len(refined) == 16
    validation = read(OUT/'runs/VALIDATION.json')
    assert validation['status'] == {'completed':640, 'failed':0}
    assert validation['max_nodal_residual'] == max(r['nodal_residual'] for r in rows)
    assert validation['max_factor_residual'] < 1.e-9
    assert validation['max_quadrature_change'] == max(r['relative_change'] for r in refined)
    ratios = []
    for n in protocol['counts']:
        s = stats['RP',n]
        ratios.append(dict(
            n=n,
            error_reduction_vs_RP_040=1-s['error_median']/rp[n]['error_median'],
            error_reduction_vs_iid=1-s['error_median']/stats['iid',n]['error_median'],
            error_ratio_RP_over_PG4096=s['error_median']/stats['PG4096',n]['error_median'],
            error_ratio_RP_over_PG8192=s['error_median']/stats['PG8192',n]['error_median'],
            time_ratio_PG4096_over_RP=stats['PG4096',n]['construction_s_median']/s['construction_s_median'],
            time_ratio_PG8192_over_RP=stats['PG8192',n]['construction_s_median']/s['construction_s_median']))
    return dict(ell=protocol['ell'], audit=checks, validation=validation,
                records_per_method=Counter(row['method'] for row in rows),
                ratios_of_medians=ratios)


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
