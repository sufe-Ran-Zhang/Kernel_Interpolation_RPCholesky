"""Original iid/candidate sampler on the disconnected domain.

The five random coordinates per candidate preserve the recorded seed streams.
Only the first three locate the point; Sobol quadrature uses exactly three.
"""
import math
import numpy as np
from numba import njit
EYE_R=.047
MOUTH_HALF=.035
EYES=np.array([[-.4,.4],[.4,.4]])
AREAS=np.array([math.pi*(1-.9**2),2*MOUTH_HALF,math.pi*EYE_R**2,math.pi*EYE_R**2])
CDF_DISCONNECTED=np.cumsum(AREAS)/sum(AREAS)

@njit
def primitive_point(j,u,v,w):
    if j==0:
        radius=math.sqrt(.9**2+(1-.9**2)*u);theta=2*math.pi*v
        return np.array([radius*math.cos(theta),radius*math.sin(theta)])
    if j==1:
        x=u-.5;return np.array([x,.625*x*x-.5+2*MOUTH_HALF*(v-.5)])
    radius=EYE_R*math.sqrt(u);theta=2*math.pi*v
    return EYES[j-2]+np.array([radius*math.cos(theta),radius*math.sin(theta)])

@njit
def map_uniform(uniform):
    out=np.empty((len(uniform),2));count=0
    for u in uniform:
        j=0
        while j<len(CDF_DISCONNECTED)-1 and u[0]>CDF_DISCONNECTED[j]:j+=1
        out[count]=primitive_point(j,u[1],u[2],u[3]);count+=1
    return out[:count].copy()

@njit
def contains_points(x):
    result=np.zeros(len(x),dtype=np.bool_)
    for i in range(len(x)):
        xx,yy=x[i];radius2=xx*xx+yy*yy
        good=(.9**2<=radius2<=1) or (abs(xx)<=.5 and abs(yy-(.625*xx*xx-.5))<=MOUTH_HALF)
        for eye in EYES:
            good=good or ((xx-eye[0])**2+(yy-eye[1])**2<=EYE_R**2)
        result[i]=good
    return result

def sample(n,rng):
    pieces=[];remaining=n
    while remaining:
        points=map_uniform(rng.random((max(256,remaining+32),5)))
        take=min(remaining,len(points));pieces.append(points[:take]);remaining-=take
    return np.vstack(pieces)
