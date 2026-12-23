"""Shared numerical core for unit-diagonal continuous kernels.

Both experiments call this exact RP routine. Kernel evaluation and the
area-uniform proposal/screening modules are function arguments. Gaussian
CVS uses the same initializer, residual solve, acceptance and factor append.
No fast-math transformations or discretization of the sampling law are used.
"""
import math
import numpy as np
from numba import njit


@njit
def residual(x, nodes, factor, m, ell, kernel):
    v = np.empty(m)
    p = 1.
    for i in range(m):
        z = kernel(x, nodes[i], ell)
        for j in range(i):
            z -= factor[i,j]*v[j]
        v[i] = z/factor[i,i]
        p -= v[i]*v[i]
    if not np.isfinite(p) or p < -1e-8:
        raise ValueError('Invalid conditional residual')
    return max(p, 0.), v


@njit
def conditional(nodes, factor, m, ell, kernel, prepare, propose, rng, cap):
    state = prepare(nodes, m, ell)
    x = np.empty(nodes.shape[1])
    for count in range(1, cap+1):
        u, possible = propose(x, nodes, m, ell, state, rng)
        if not possible:
            continue
        p, v = residual(x, nodes, factor, m, ell, kernel)
        if u < p:
            return x, p, v, count
    raise RuntimeError('Conditional proposal limit exceeded')


@njit
def append(nodes, factor, m, x, p, v):
    if p <= 1e-14:
        raise ValueError('Numerically zero pivot')
    nodes[m] = x
    factor[m,:m] = v
    factor[m,m] = math.sqrt(p)


@njit
def rpcholesky(n, dimension, ell, kernel, prepare, propose, rng, cap, draw_cap=10000000):
    nodes = np.empty((n,dimension))
    factor = np.zeros((n,n))
    draws = np.empty(n,np.int64)
    total = 0
    for m in range(n):
        x,p,v,count = conditional(nodes,factor,m,ell,kernel,prepare,propose,rng,min(cap-total,draw_cap))
        append(nodes,factor,m,x,p,v)
        draws[m] = count
        total += count
    return nodes,factor,draws


@njit
def gibbs(n, dimension, sweeps, ell, kernel, prepare, propose, rng, cap):
    nodes,factor,initial = rpcholesky(n,dimension,ell,kernel,prepare,propose,rng,cap*n,cap)
    draws = np.empty(n*(sweeps+1),np.int64)
    draws[:n] = initial
    gram = np.empty((n,n))
    for i in range(n):
        for j in range(n):
            gram[i,j] = kernel(nodes[i],nodes[j],ell)
    m=n-1
    for step in range(n,n*(sweeps+1)):
        j=rng.integers(0,n)
        if j!=m:
            nodes[j]=nodes[m]
            for k in range(m):
                if k!=j:
                    gram[k,j]=gram[j,k]=gram[m,k]
            gram[j,j]=1.
        if m:
            factor[:m,:m]=np.linalg.cholesky(gram[:m,:m])
        x,p,v,count=conditional(nodes,factor,m,ell,kernel,prepare,propose,rng,cap)
        append(nodes,factor,m,x,p,v)
        draws[step]=count
        for k in range(m):
            gram[k,m]=gram[m,k]=kernel(nodes[k],x,ell)
        gram[m,m]=1.
    return nodes,factor,draws
