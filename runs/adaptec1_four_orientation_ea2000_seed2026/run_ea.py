"""Paired short-run test of pin-aware WireMask orientation masks."""
import csv
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from numba import njit

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "adaptec1_mutation_seed2026_20000_matched"))
from compiled_replay import VerifiedDecoder, decode_core, place

MODES = (4,)
SEEDS = ((2023, 2026),)
INIT, EA = 20, 2000


@njit(cache=True)
def decode(order, guide, footprints, starts, nets, offsets, net_count, grid, step, angle_count):
    occupied = np.zeros((grid, grid), dtype=np.int8)
    integral = np.zeros((grid+1, grid+1), dtype=np.int32)
    placed = np.empty_like(guide)
    angles = np.zeros(len(order), dtype=np.int64)
    low = np.full((net_count, 2), 1000000000, dtype=np.int64)
    high = np.full((net_count, 2), -1000000000, dtype=np.int64)
    cx, cy = np.empty(grid, dtype=np.int64), np.empty(grid, dtype=np.int64)
    for i in order:
        for x in range(grid):
            cumulative = 0
            for y in range(grid):
                cumulative += occupied[x,y]
                integral[x+1,y+1] = integral[x,y+1] + cumulative
        gx, gy = guide[i]
        best_cost, best_distance = 1000000000, 1000000000
        best_x, best_y, best_angle = -1, -1, -1
        for angle in range(angle_count):
            w, h = footprints[angle,i]
            nx, ny = grid-w+1, grid-h+1
            cx[:nx] = 0
            cy[:ny] = 0
            for pin in range(starts[i], starts[i+1]):
                net = nets[pin]
                if low[net,0] == 1000000000:
                    continue
                for x in range(nx):
                    px = 2*x*step + offsets[angle,pin,0]
                    cx[x] += max(low[net,0]-px, px-high[net,0], 0)
                for y in range(ny):
                    py = 2*y*step + offsets[angle,pin,1]
                    cy[y] += max(low[net,1]-py, py-high[net,1], 0)
            min_y = cy[:ny].min()
            for x in range(nx):
                if cx[x]+min_y>best_cost:
                    continue
                for y in range(ny):
                    cost = cx[x]+cy[y]
                    distance = (x-gx)**2+(y-gy)**2
                    if (cost, distance, x, y, angle) >= (best_cost, best_distance, best_x, best_y, best_angle):
                        continue
                    overlap = integral[x+w,y+h]-integral[x,y+h]-integral[x+w,y]+integral[x,y]
                    if overlap == 0:
                        best_cost, best_distance = cost, distance
                        best_x, best_y, best_angle = x, y, angle
        if best_angle < 0:
            return placed, angles, np.inf
        angles[i] = best_angle
        place(i,best_x,best_y,occupied,placed,low,high,footprints[best_angle],
              starts,nets,offsets[best_angle],step)
    return placed, angles, (high-low).sum()/2.0


def geometry(decoder):
    sizes = np.stack([decoder.sizes[:,::-1] if k%2 else decoder.sizes for k in range(4)])
    _, starts, nets, original, *_ = decoder.data
    result = np.empty((4,len(original),2), dtype=np.int64)
    for i, (w,h) in enumerate(decoder.sizes):
        a = slice(starts[i], starts[i+1])
        x,y = original[a].T
        result[:,a,0] = np.stack((x,2*h-y,2*w-x,y))
        result[:,a,1] = np.stack((y,x,2*h-y,2*w-x))
    assert np.array_equal(result[0],original)
    return sizes, (sizes+decoder.step-1)//decoder.step, result


def check_layout(decoder, xy, angles, sizes, score):
    points = xy*decoder.step
    shape = sizes[angles,np.arange(len(xy))]
    assert (points>=0).all() and (points+shape<=decoder.grid*decoder.step).all()
    i,j=np.tril_indices(len(xy),-1)
    assert not ((points[i]<points[j]+shape[j]) & (points[j]<points[i]+shape[i])).all(axis=1).any()
    boxes=[[] for _ in range(decoder.net_count)]
    for i,pins in enumerate(decoder.pins):
        x,y=points[i]+shape[i]/2
        for net,px,py in pins:
            dx,dy=np.array([px,py])-decoder.sizes[i]/2
            u,v=((dx,dy),(-dy,dx),(-dx,-dy),(dy,-dx))[angles[i]]
            boxes[net].append((x+u,y+v))
    assert sum(np.ptp(b,axis=0).sum() for b in boxes)==score


def run():
    d=VerifiedDecoder()
    sizes, footprints, offsets=geometry(d)
    _, starts, nets, _, *rest=d.data
    order=np.arange(len(d.names),dtype=np.int64)
    fixed=np.empty((0,3),dtype=np.int64)
    data=(footprints,starts,nets,offsets,*rest)
    results=[]
    for init_seed,ea_seed in SEEDS:
        ir=random.Random(str(init_seed))
        er=random.Random(str(ea_seed))
        guides=[np.array([divmod(ir.randrange(d.grid**2),d.grid) for i in order]) for _ in range(INIT)]
        swaps=[er.sample(range(len(order)),2) for _ in range(EA)]
        for proposed in guides:
            old,score=decode_core(order,proposed,fixed,*d.data)
            xy,angles,new=decode(order,proposed,*data,1)
            assert new==score and (not np.isfinite(score) or np.array_equal(old,xy))
        for count in MODES:
            best=np.inf
            rows=[]
            legal=[0,0]
            accepted=[0,0]
            start=perf_counter()
            for k in range(INIT+EA):
                phase=int(k>=INIT)
                if phase==0:
                    proposed=guides[k]
                    pair=[]
                else:
                    pair=swaps[k-INIT]
                    proposed=guide.copy()
                    proposed[pair]=proposed[pair[::-1]]
                xy,angles,score=decode(order,proposed,*data,count)
                legal[phase]+=int(np.isfinite(score))
                keep=score<best
                if keep:
                    check_layout(d,xy,angles,sizes,score)
                    best,guide,final,orientation=score,proposed,xy,angles
                    accepted[phase]+=1
                rows.append(['ea' if phase else 'init',k-INIT+1 if phase else k+1,
                             score if np.isfinite(score) else '',best,int(keep),
                             *(d.names[i] for i in pair),*(['',''] if not pair else [])])
                if phase and (k-INIT+1)%500==0:
                    print(f'EA {k-INIT+1}/{EA}, best MHPWL {best:g}',flush=True)
                if k==INIT-1:
                    assert np.isfinite(best)
                    initial=best
            stem=f'{init_seed}_{ea_seed}_{count}angles'
            with (OUT/f'{stem}_curve.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['phase','attempt','mhpwl','best_mhpwl','accepted','macro_a','macro_b'])
                w.writerows(rows)
            with (OUT/f'{stem}_layout.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['macro','x','y','width','height','orientation_deg_ccw'])
                for i in order:
                    w.writerow([d.names[i],*(final[i]*d.step),*sizes[orientation[i],i],90*orientation[i]])
            record=dict(init_seed=init_seed,ea_seed=ea_seed,orientation_count=count,
                        initial_mhpwl=initial,final_mhpwl=best,init_legal=legal[0],ea_legal=legal[1],
                        ea_accepted=accepted[1],angles=np.bincount(orientation,minlength=4).tolist(),
                        seconds=perf_counter()-start)
            results.append(record)
            print(json.dumps(record),flush=True)
    (OUT/'summary.json').write_text(json.dumps(dict(init=INIT,ea=EA,results=results),indent=2))


if __name__=='__main__':
    run()
