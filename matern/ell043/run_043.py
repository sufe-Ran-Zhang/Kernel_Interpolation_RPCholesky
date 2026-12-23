"""Matérn scale 0.43. Use the original construction, timing and error estimators."""
from pathlib import Path
import os
import sys

for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from matern import experiment
from matern.kernel import MaternKernel
from fixed_target import main

if __name__ == '__main__':
    experiment.CONFIG['ell'] = 0.43
    experiment.MATRIX = MaternKernel(nu=2.5, length_scale=experiment.CONFIG['ell'])
    main('matern')
