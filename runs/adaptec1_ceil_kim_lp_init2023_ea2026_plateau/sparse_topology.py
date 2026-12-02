"""Remove redundant edges in a DAG using bitsets."""
import numpy as np
from numba import njit


@njit(cache=True)
def select(rank, keys):
    n = len(rank)
    count = len(keys)
    start = np.zeros(n+1, dtype=np.int64)
    for key in keys:
        start[key//n+1] += 1
    start = np.cumsum(start)
    words = (n+63)//64
    reach = np.zeros((n, words), dtype=np.uint64)
    answer = np.zeros(count, dtype=np.bool_)
    for a in range(n-1,-1,-1):
        for k in range(start[a],start[a+1]):
            b=keys[k]%n
            word=b//64
            bit=np.uint64(1)<<np.uint64(b%64)
            if reach[a,word]&bit:
                continue
            answer[k]=True
            reach[a,word]|=bit
            for i in range(words):
                reach[a,i]|=reach[b,i]
    return answer


def reduce_edges(first,second,topology):
    rank=np.empty(len(topology),dtype=np.int64)
    rank[topology]=np.arange(len(topology))
    assert (rank[first]<rank[second]).all()
    key=rank[first]*len(rank)+rank[second]
    idx=np.argsort(key)
    picked=idx[select(rank,key[idx])]
    edges=np.vstack((first[picked],second[picked]))
    return edges[:,np.lexsort((edges[1],edges[0]))].copy()
