"""Fixed matern experiment parameters and modules."""
from pathlib import Path
import json
import numpy as np
import rpcholesky_core as core
from .kernel import MaternKernel, matern52
from . import domain
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'config.json').read_text())
MATRIX=MaternKernel(nu=2.5,length_scale=.4)
SCALAR=matern52

from scipy.stats import qmc
def target(x):return np.cos(np.pi/2+np.pi*np.sum(x,axis=1))
def sample(n,rng):return rng.random((n,5))
def contains(x):return np.all((x>=0)&(x<=1),axis=1)
def quadrature(power):
    u=qmc.Sobol(5,scramble=False).random_base2(power)
    return u,u
