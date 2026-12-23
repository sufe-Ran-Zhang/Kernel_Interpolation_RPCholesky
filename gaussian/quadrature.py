"""Three-coordinate Sobol map for the disconnected Gaussian test domain."""
import math
import numpy as np
from numba import njit
from scipy.stats import qmc

EYE_RADIUS = .047
STRIP_HALF_WIDTH = .035
EYES = np.array([[-.4, .4], [.4, .4]])
AREAS = np.array([math.pi*(1-.9**2), 2*STRIP_HALF_WIDTH,
                  math.pi*EYE_RADIUS**2, math.pi*EYE_RADIUS**2])
CDF = np.cumsum(AREAS)/sum(AREAS)


@njit
def _map_points(unit):
    points = np.empty((len(unit), 2))
    for i in range(len(unit)):
        choice, u, v = unit[i, 0], unit[i, 1], unit[i, 2]
        component = 0
        while component < 3 and choice > CDF[component]:
            component += 1
        if component == 0:
            radius = math.sqrt(.9**2+(1-.9**2)*u)
            theta = 2*math.pi*v
            points[i, 0] = radius*math.cos(theta)
            points[i, 1] = radius*math.sin(theta)
        elif component == 1:
            x = u-.5
            points[i, 0] = x
            points[i, 1] = .625*x*x-.5+2*STRIP_HALF_WIDTH*(v-.5)
        else:
            radius = EYE_RADIUS*math.sqrt(u)
            theta = 2*math.pi*v
            points[i, 0] = EYES[component-2, 0]+radius*math.cos(theta)
            points[i, 1] = EYES[component-2, 1]+radius*math.sin(theta)
    return points


def map_to_domain(unit):
    unit = np.asarray(unit, dtype=np.float64)
    if unit.ndim != 2 or unit.shape[1] != 3:
        raise ValueError('The disconnected-domain map requires exactly three coordinates.')
    if not np.isfinite(unit).all() or np.any(unit < 0) or np.any(unit >= 1):
        raise ValueError('Sobol coordinates must lie in [0,1).')
    return _map_points(np.ascontiguousarray(unit))


def sobol_points(power):
    unit = qmc.Sobol(3, scramble=False).random_base2(power)
    return unit, map_to_domain(unit)
