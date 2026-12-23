"""Unchanged Gaussian Smile geometry and conservative screening."""
import math
import numpy as np
from numba import njit

@njit
def geometry():
    # Equal-area cells within each primitive: angular sectors, x-strips, disks.
    a, b = 96, 32
    area = np.empty(a+b+2)
    centers = np.zeros((len(area),2))
    radii = np.empty(len(area))
    for i in range(a):
        theta = 2*math.pi*(i+.5)/a
        centers[i] = np.array([.95*math.cos(theta), .95*math.sin(theta)])
        radii[i] = .05 + math.pi/a
        area[i] = math.pi*(1-.9**2)/a
    for i in range(b):
        t = (i+.5)/b-.5
        centers[a+i] = np.array([t, .625*t*t-.5])
        radii[a+i] = .035 + math.sqrt(1+.625**2)/(2*b)
        area[a+i] = .07/b
    for i in range(2):
        centers[a+b+i] = np.array([-.4+.8*i, .4])
        radii[a+b+i] = .047
        area[a+b+i] = math.pi*.047**2
    return area, centers, radii


@njit
def cell_point(i, rng):
    u, v = rng.random(), rng.random()
    if i < 96:
        r = math.sqrt(.81 + .19*u)
        theta = (i+v)*(2*math.pi/96)
        return np.array([r*math.cos(theta), r*math.sin(theta)])
    if i < 128:
        t = (i-96+u)/32-.5
        return np.array([t,.625*t*t-.5+.07*(v-.5)])
    r = .047*math.sqrt(u)
    theta = 2*math.pi*v
    return np.array([-.4+.8*(i-128)+r*math.cos(theta),.4+r*math.sin(theta)])


@njit
def cell_limits(nodes, m, centers, radii, ell):
    limits = np.ones(len(radii))
    closest = np.zeros(len(radii),np.int64)
    for i in range(len(radii)):
        distance2 = 1e30
        for j in range(m):
            d = (nodes[j,0]-centers[i,0])**2 + (nodes[j,1]-centers[i,1])**2
            if d < distance2:
                distance2,closest[i] = d,j
        if m:
            radius = math.sqrt(distance2) + radii[i]
            limits[i] = min(1., -math.expm1(-(radius/ell)**2)+1e-13)
    return limits, closest


@njit
def prepare(nodes, m, ell):
    area, centers, radii = geometry()
    limits, closest = cell_limits(nodes, m, centers, radii, ell)
    cdf = np.cumsum(area)
    cdf /= cdf[-1]
    return limits, closest, cdf


@njit
def propose(x, nodes, m, ell, state, rng):
    limits, closest, cdf = state
    cell = np.searchsorted(cdf, rng.random(), side='right')
    u = rng.random()
    if u >= limits[cell]:
        return u, False
    x[:] = cell_point(cell, rng)
    if m:
        j = closest[cell]
        d2 = (x[0]-nodes[j,0])**2+(x[1]-nodes[j,1])**2
        if u >= -math.expm1(-d2/(ell*ell))+1e-13:
            return u, False
    return u, True


