"""Compare displacement and pin-MHPWL objectives on the same round-grid topology."""
import csv
import importlib.util
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, RUNS / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load('rounding', 'adaptec1_rounding_lp_short_20261118/compare_rounding.py')
refine = load('refine', 'adaptec1_fixed_topology_hpwl_refinement/refine.py')


def main():
    decoder = legacy.VerifiedDecoder()
    extent = decoder.grid * decoder.step
    legalizer = legacy.Legalizer(decoder.sizes, extent, decoder.step)
    footprints = np.maximum(1, np.rint(decoder.sizes / decoder.step).astype(np.int64))
    order = np.arange(len(decoder.names), dtype=np.int64)
    fixed = np.empty((0, 3), dtype=np.int64)
    rng = random.Random("2023")
    trace = refine.matched.read_csv(RUNS / 'adaptec1_round_lp_init2023_ea2026_plateau/curve.csv')
    for trial in range(1,101):
        guide = np.array([divmod(rng.randrange(decoder.grid**2), decoder.grid) for _ in order])
        grid, decoded = legacy.decode_core(order, guide, fixed, footprints, *decoder.data[1:])
        if not np.isfinite(decoded):
            continue
        raw = grid * decoder.step
        if legalizer.legal(raw):
            continue
        start = perf_counter()
        min_move = legalizer.repair(grid, footprints)
        move_seconds = perf_counter() - start
        if min_move is not None:
            break
    else:
        raise RuntimeError("No qualifying candidate")
    reference = trace[trial-1]
    assert reference['phase']=='init' and int(reference['attempt'])==trial
    assert legacy.evaluate(decoder,min_move)==float(reference['candidate_mhpwl'])
    assert int(np.abs(min_move-raw).sum())==int(reference['repair_l1'])
    axis, first, second = refine.separations(grid, footprints)
    assert len(axis)==len(order)*(len(order)-1)//2
    pins = [(i,net,x,y) for i,pins in enumerate(decoder.pins) for net,x,y in pins]
    owners,nets,px,py = map(np.array,zip(*pins))
    owners,nets = owners.astype(int),nets.astype(int)
    start = perf_counter()
    coords, objective = [], 0
    for k,offset in enumerate((px,py)):
        mask = axis==k
        loc, cost = refine.solve_axis(raw,decoder.sizes,k,first[mask],second[mask],
                                       owners,nets,offset,decoder.net_count,extent,None)
        coords.append(loc)
        objective+=cost
    min_hpwl=np.column_stack(coords)
    hpwl_seconds=perf_counter()-start
    results={}
    for label,xy,seconds in [('raw',raw,None),('min_displacement',min_move,move_seconds),
                             ('min_mhpwl',min_hpwl,hpwl_seconds)]:
        score=legacy.evaluate(decoder,xy)
        overlap_count=int((legalizer.gaps(xy,decoder.sizes).max(axis=1)<0).sum())
        overflow_count=int(((xy<0)|(xy+decoder.sizes>extent)).any(axis=1).sum())
        violations=int((xy[second,axis]-xy[first,axis]<decoder.sizes[first,axis]).sum())
        if label!='raw':
            assert overlap_count==overflow_count==violations==0
        if label=='min_mhpwl':
            assert abs(objective-score)<1e-6 and score<=legacy.evaluate(decoder,min_move)
        distance=np.abs(xy-raw)
        results[label]=dict(mhpwl=score,overlapping_pairs=overlap_count,out_of_bounds_macros=overflow_count,
                            violated_separations=violations,total_l1=int(distance.sum()),
                            moved_macros=int(distance.any(axis=1).sum()),max_axis=int(distance.max()),
                            seconds=seconds)
        with (OUT/f'{label}_layout.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['macro','x','y','width','height'])
            writer.writerows((name,*pos,*size) for name,pos,size in zip(decoder.names,xy,decoder.sizes))
    report=dict(benchmark='adaptec1',initialization_seed=2023,initialization_trial=trial,
                grid=decoder.grid,step=decoder.step,original_separations=len(axis),results=results)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
