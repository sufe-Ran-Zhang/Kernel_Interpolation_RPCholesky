"""Unchanged iid and exact P-greedy controls, generated directly from seeds."""
import heapq
import numpy as np

def exact_greedy(nmax):
    nodes = np.zeros(nmax)
    nodes[1] = 1.
    heap = [(-1., 0., 1.)]
    for m in range(2, nmax):
        _, a, b = heapq.heappop(heap)
        mid = (a+b)/2
        nodes[m] = mid
        # The leftmost interval resolves equal-length ties deterministically.
        heapq.heappush(heap, (-(mid-a), a, mid))
        heapq.heappush(heap, (-(b-mid), mid, b))
    return nodes

def errors(nodes,checkpoints):
    answer=[]
    for n in checkpoints:
        x=np.sort(nodes[:n])
        h=max(2*x[0],2*(1-x[-1]),np.diff(x).max())
        answer.append(h/np.hypot(h,np.pi))
    return np.array(answer)
