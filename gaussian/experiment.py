"""Fixed gaussian experiment parameters and modules."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import rpcholesky_core as core
from .kernel import GaussianKernel, gaussian
from . import domain
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'config.json').read_text())
MATRIX=GaussianKernel(length_scale=CONFIG['ell'])
SCALAR=gaussian

from .sampling import sample,contains_points as contains
from .quadrature import sobol_points as quadrature
def target(x):return np.exp(-(x[:,0]-.1)**2-.5*x[:,1]**2)


def for_length_scale(ell):
    """Use a saved run's scale without changing the defaults for new experiments."""
    return SimpleNamespace(
        ROOT=ROOT, CONFIG=dict(CONFIG, ell=ell), MATRIX=GaussianKernel(length_scale=ell),
        SCALAR=SCALAR, core=core, domain=domain, sample=sample, contains=contains,
        quadrature=quadrature, target=target,
    )
