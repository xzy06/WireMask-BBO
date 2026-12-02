"""Measure continuous pin-HPWL refinement with fixed macro separations."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / 'adaptec1_mutation_seed2026_20000_matched'))
from compiled_replay import VerifiedDecoder, matched

FILES = {
    '2023_ceil': RUNS/'adaptec1_mutation_seed2026_20000_matched/converged/coordinate_swap_2026_layout.csv',
    '2023_round': RUNS/'adaptec1_round_lp_init2023_ea2026_plateau/layout.csv',
    **{f'{i}_{mode}': RUNS/f'adaptec1_rounding_init{i}_ea{i+3}_plateau'/folder/'layout.csv'
       for i in (2024, 2025) for mode, folder in [('ceil','ceil'),('round','round_lp')]},
}
EXPECTED = [580634,551329,592809,549908,573732,557869]


def separations(xy, sizes):
    i,j=np.tril_indices(len(xy),-1)
    delta=xy[i]-xy[j]
    gaps=np.column_stack((delta[:,0]-sizes[j,0],-delta[:,0]-sizes[i,0],
                          delta[:,1]-sizes[j,1],-delta[:,1]-sizes[i,1]))
    direction=gaps.argmax(axis=1)
    assert (gaps.max(axis=1)>=0).all()
    forward=direction%2==0
    return direction//2, np.where(forward,j,i), np.where(forward,i,j)


def solve_axis(xy, sizes, axis, first, second, owner, net, offset, net_count, extent, cap):
    n=len(xy)
    pin_count=len(owner)
    e=len(first)
    c=np.r_[np.zeros(n),np.ones(net_count),-np.ones(net_count)]
    cols=np.column_stack((np.r_[first,owner,n+net_count+net],
                          np.r_[second,n+net,owner])).ravel()
    a=coo_matrix((np.tile((1,-1),e+2*pin_count),(np.repeat(np.arange(e+2*pin_count),2),cols)),
                 shape=(e+2*pin_count,n+2*net_count)).tocsc()
    rhs=np.r_[-sizes[first,axis],-offset,offset]
    low=np.zeros(n)
    high=extent-sizes[:,axis]
    if cap is not None:
        low=np.maximum(low,xy[:,axis]-cap)
        high=np.minimum(high,xy[:,axis]+cap)
    sol=linprog(c,A_ub=a,b_ub=rhs,bounds=[*zip(low,high),*[(None,None)]*(2*net_count)],method='highs')
    assert sol.success, sol.message
    coords=np.rint(sol.x[:n]).astype(np.int64)
    assert np.max(np.abs(coords-sol.x[:n]))<1e-5
    assert ((coords>=low)&(coords<=high)).all()
    return coords, sol.fun


def main():
    d=VerifiedDecoder()
    owner,net,px,py=map(np.array,zip(*[(i,k,x,y) for i,pins in enumerate(d.pins) for k,x,y in pins]))
    owner,net=owner.astype(int),net.astype(int)
    extent=d.grid*d.step
    report=[]
    for (name,file),baseline in zip(FILES.items(),EXPECTED,strict=True):
        saved={r['macro']:r for r in matched.read_csv(file)}
        cols=('x','y') if 'x' in next(iter(saved.values())) else ('internal_x','internal_y')
        xy=np.array([[int(float(saved[m][c])) for c in cols] for m in d.names])
        assert (xy>=0).all() and (xy+d.sizes<=extent).all()
        axis,first,second=separations(xy,d.sizes)
        original=d.official_hpwl(xy/d.step)
        assert original==baseline,(file,original)
        for cap in (d.step,None):
            start=perf_counter()
            result=[]
            objective=0
            for k,offset in enumerate((px,py)):
                mask=axis==k
                coords, cost=solve_axis(xy,d.sizes,k,first[mask],second[mask],owner,net,offset,d.net_count,extent,cap)
                result.append(coords)
                objective+=cost
            out=np.column_stack(result)
            assert (out[second,axis]-out[first,axis]>=d.sizes[first,axis]).all()
            score=float(d.official_hpwl(out/d.step))
            assert abs(score-objective)<1e-6 and score<=original
            dis=np.abs(out-xy)
            with (OUT/f'{name}_{cap or "free"}_layout.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['macro','x','y','width','height'])
                w.writerows((m,*pos,*size) for m,pos,size in zip(d.names,out,d.sizes))
            row=dict(name=name,max_axis_move=cap,before=float(original),after=score,
                     gain_pct=100*(1-score/original),moved=int((dis>0).any(axis=1).sum()),
                     max_actual_axis_move=int(dis.max()),seconds=perf_counter()-start)
            report.append(row)
            print(json.dumps(row),flush=True)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
