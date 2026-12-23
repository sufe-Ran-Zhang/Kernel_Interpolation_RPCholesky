import numpy as np

def gap_statistics(nodes,checkpoints):
    errors=[];traces=[]
    for n in checkpoints:
        x=np.sort(nodes[:n,0]).astype(np.longdouble)
        gaps=np.diff(np.r_[np.longdouble(0),x,np.longdouble(1)])
        assert np.all(gaps>0)
        h=max(2*gaps[0],2*gaps[-1],np.max(gaps[1:-1]))
        pi=np.arccos(np.longdouble(-1))
        errors.append(float(h/np.sqrt(h*h+pi*pi)))
        interior=gaps[1:-1];small=interior<.02;terms=np.empty_like(interior)
        z=interior[small]
        terms[small]=z*z*(1/6-z*z/90+z**4/945-z**6/9450)
        z=interior[~small];terms[~small]=(z/np.tanh(z)-1)/2
        traces.append(float(terms.sum()+np.sum(gaps[[0,-1]]*np.tanh(gaps[[0,-1]]))/2))
    return np.array(errors),np.array(traces)
