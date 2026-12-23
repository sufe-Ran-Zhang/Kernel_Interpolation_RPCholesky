import math
import numpy as np
from numba import njit
import rpcholesky_core as core

@njit
def green(x,y,alpha):
    return math.cosh(alpha*min(x[0],y[0]))*math.cosh(alpha*(1-max(x[0],y[0])))/(alpha*math.sinh(alpha))


@njit
def green_diagonal(x,alpha):
    return math.cosh(alpha*x[0])*math.cosh(alpha*(1-x[0]))/(alpha*math.sinh(alpha))


@njit
def green_unit(x,y,alpha):
    # Internal congruence scaling, not a change to the physical kernel.
    # K=D*K_unit*D, L_physical=D*L_unit and P_physical^2=d(x)*P_unit^2.
    if x[0]==y[0]:return 1.
    return green(x,y,alpha)/math.sqrt(green_diagonal(x,alpha)*green_diagonal(y,alpha))


@njit
def green_prepare(nodes,m,alpha):
    order=np.argsort(nodes[:m,0])
    sorted_x=nodes[:m,0][order]
    diagonal=np.empty(m)
    for j in range(m):diagonal[j]=green_diagonal(nodes[order[j]],alpha)
    return math.cosh(alpha)/(alpha*math.sinh(alpha)),sorted_x,order,diagonal


@njit
def green_propose_basic(x,nodes,m,alpha,state,rng):
    # Draw q0 proportional to the original k(x,x). The common unit core
    # accepts with P_unit^2=P_physical^2/k(x,x), so the diagonal cancels.
    while True:
        x[0]=rng.random()
        diagonal=green_diagonal(x,alpha)
        if rng.random()*state[0]<diagonal:
            return rng.random(),True


@njit
def green_propose(x,nodes,m,alpha,state,rng):
    threshold,_=green_propose_basic(x,nodes,m,alpha,state,rng)
    if m:
        sorted_x,order,diagonals=state[1],state[2],state[3]
        j=np.searchsorted(sorted_x,x[0])
        if j==m:j=m-1
        elif j>0 and x[0]-sorted_x[j-1]<sorted_x[j]-x[0]:j-=1
        diagonal=green_diagonal(x,alpha)
        value=green(x,nodes[order[j]],alpha)
        # Projection onto all selected nodes can only reduce the residual
        # relative to projection onto this one node. This is only a screen;
        # every retained proposal is evaluated by the shared dense core.
        bound=1.-value*value/(diagonal*diagonals[j])
        margin=64*(m+1)*np.finfo(np.float64).eps
        if threshold>=max(0.,bound)+margin:return threshold,False
    return threshold,True

def select(n, seed, cap=None):
    legacy=np.random.RandomState(seed).get_state()
    bitgen=np.random.MT19937()
    bitgen.state={'bit_generator':'MT19937','state':{'key':legacy[1],'pos':legacy[2]}}
    rng=np.random.Generator(bitgen)
    return core.rpcholesky(n,1,1.,green_unit,green_prepare,green_propose,rng,
                          max(100000000,100*n*n) if cap is None else cap,10000000)
