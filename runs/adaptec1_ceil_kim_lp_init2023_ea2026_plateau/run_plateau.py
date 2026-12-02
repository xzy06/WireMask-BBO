"""Round + LP trajectory matched to the saved ceil baseline."""
import csv
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
spec = importlib.util.spec_from_file_location("rounding", RUNS / "adaptec1_rounding_lp_short_20261118/compare_rounding.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
BASELINE = RUNS / "adaptec1_mutation_seed2026_20000_matched/converged/coordinate_swap_2026_summary.json"
WORKERS = 7
BATCH = 21


spec = importlib.util.spec_from_file_location("refinement", RUNS / "adaptec1_fixed_topology_hpwl_refinement/refine.py")
refine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(refine)


def setup():
    global decoder, legalizer, data, order, fixed, cache, pin_owner, pin_net, offsets
    decoder = m.VerifiedDecoder()
    legalizer = m.Legalizer(decoder.sizes, decoder.grid*decoder.step, decoder.step)
    order = np.arange(len(decoder.names), dtype=np.int64)
    fixed = np.empty((0, 3), dtype=np.int64)
    data = decoder.data
    owner, net, x, y = map(np.array, zip(*[(i, k, x, y) for i, pins in enumerate(decoder.pins)
                                          for k, x, y in pins]))
    pin_owner, pin_net, offsets = owner.astype(int), net.astype(int), (x,y)
    cache = OrderedDict()


def reduce_edges(first, second, topology):
    rank = {int(node): i for i, node in enumerate(topology)}
    graph = [[] for _ in topology]
    for a, b in zip(first.tolist(), second.tolist()):
        assert rank[a] < rank[b]
        graph[a].append(b)
    reachable = [0] * len(graph)
    edges = []
    for a in reversed(topology.tolist()):
        seen = 0
        for b in sorted(graph[a], key=rank.__getitem__):
            bit = 1 << b
            if not seen & bit:
                edges.append((a,b))
                seen |= bit | reachable[b]
        reachable[a] = seen
    return np.asarray(sorted(edges), dtype=np.int64).reshape(-1,2).T


def evaluate(guide):
    layout, decoded = m.decode_core(order, guide, fixed, *data)
    if not math.isfinite(decoded):
        return None, "decode_failed", None, None
    raw = layout*decoder.step
    axis, first, second = refine.separations(raw, decoder.sizes)
    graphs = []
    for k in range(2):
        mask = axis==k
        graphs.append(reduce_edges(first[mask],second[mask],np.argsort(raw[:,k],kind="stable")))
    key = tuple(g.tobytes() for g in graphs)
    if key in cache:
        cache.move_to_end(key)
        score,candidate = cache[key]
        status = "legal_cached"
    else:
        coords, score = [], 0
        for k, (src,dst) in enumerate(graphs):
            locations, objective = refine.solve_axis(raw,decoder.sizes,k,src,dst,
                pin_owner,pin_net,offsets[k],decoder.net_count,legalizer.stop,None)
            coords.append(locations)
            score += objective
        candidate = np.column_stack(coords)
        assert abs(m.evaluate(decoder,candidate)-score)<1e-6
        score = float(round(score,6))
        cache[key] = score,candidate
        if len(cache)>512:
            cache.popitem(last=False)
        status = "legal"
    assert (candidate[second,axis]-candidate[first,axis]>=decoder.sizes[first,axis]).all()
    assert (candidate>=0).all() and (candidate+decoder.sizes<=legalizer.stop).all()
    return score,status,int(np.abs(candidate-raw).sum()),candidate


def checkpoint(layout, guide, summary):
    temp = OUT / "layout.tmp"
    with temp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["macro","x","y","width","height"])
        writer.writerows((name,*xy,*wh) for name,xy,wh in zip(decoder.names,layout,decoder.sizes))
    temp.replace(OUT / "layout.csv")
    np.save(OUT / "guide.npy", guide)
    temp = OUT / "summary.tmp"
    temp.write_text(json.dumps(summary, indent=2))
    temp.replace(OUT / "summary.json")
    print(json.dumps(summary), flush=True)


def main():
    setup()
    base = json.loads(BASELINE.read_text())
    assert base["seed"]=="2026" and base["initial_mhpwl"]==639100
    assert base["attempts"]==30000 and base["final_mhpwl"]==580634 and base["stopped"]
    init_rng = random.Random("2023")
    rng = random.Random("2026")
    guides = [np.array([divmod(init_rng.randrange(decoder.grid**2),decoder.grid)
                        for _ in order], dtype=np.int64) for _ in range(100)]
    for _ in range(100*len(order)):
        rng.randrange(decoder.grid**2)
    # Confirm input generation agrees with the saved baseline initialization.
    reference, reference_guide = decoder.initial_state()
    assert np.array_equal(guides[56], reference_guide)
    assert m.evaluate(decoder,reference*decoder.step)==639100
    seen=0
    best=math.inf
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=setup) as pool, (OUT/"curve.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["phase","attempt","candidate_mhpwl","best_mhpwl","accepted","status","repair_l1",
                         "macro_a","macro_b","elapsed_seconds"])
        for i,(proposed,result) in enumerate(zip(guides,pool.map(evaluate,guides)),1):
            score,status,movement,candidate=result
            choose=score is not None and score<best
            if choose:
                best,guide,layout=score,proposed,candidate
                init_winner=i
            seen+=score is not None
            writer.writerow(["init",i,score,best,int(choose),status,movement,"","",perf_counter()-start])
        assert math.isfinite(best)
        checkpoints={0:best}
        record=dict(init_seed=2023,ea_seed=2026,init_attempts=100,init_legal=seen,init_winner=init_winner,
                    init_best=best,attempts=0,final_mhpwl=best,accepted=0,failures=0,stopped=False,
                    base_mhpwl=580634, mode="ceil_kim_lp_every_evaluation",elapsed_seconds=perf_counter()-start,checkpoints=checkpoints)
        f.flush()
        checkpoint(layout,guide,record)
        pairs=[]
        attempt=accepted=failures=last_accept=0
        while True:
            limit = min(BATCH, 1000 - attempt%1000)
            pairs.extend(rng.sample(range(len(order)),2) for _ in range(limit-len(pairs)))
            proposals=[]
            for a,b in pairs:
                proposal=guide.copy()
                proposal[[a,b]]=proposal[[b,a]]
                proposals.append(proposal)
            # Evaluate against the same parent in parallel. Once a proposal is
            # accepted, reevaluate later pairs against the new parent.
            results=list(pool.map(evaluate,proposals))
            consumed=0
            for (a,b),proposed,result in zip(pairs,proposals,results):
                score,status,movement,candidate=result
                attempt+=1
                consumed+=1
                failures+=score is None
                choose=score is not None and score<best
                if choose:
                    guide,layout,best=proposed,candidate,score
                    accepted+=1
                    last_accept=attempt
                writer.writerow(["ea",attempt,score,best,int(choose),status,movement,
                                 decoder.names[a],decoder.names[b],perf_counter()-start])
                if choose:
                    break
            pairs=pairs[consumed:]
            if attempt%1000:
                continue
            if attempt%5000==0:
                checkpoints[attempt]=best
            gain=None
            if attempt>=15000 and attempt%5000==0:
                old=checkpoints[attempt-10000]
                gain=100*(old-best)/old
            stopped=gain is not None and gain<0.1
            assert legalizer.legal(layout) and m.evaluate(decoder,layout)==best
            record.update(attempts=attempt,final_mhpwl=best,accepted=accepted,failures=failures,
                          last_accepted_at=last_accept,window_10000_gain_pct=gain,
                          stopped=stopped,elapsed_seconds=perf_counter()-start)
            f.flush()
            checkpoint(layout,guide,record)
            if stopped:
                return


if __name__=="__main__":
    main()
