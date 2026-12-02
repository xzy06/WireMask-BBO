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
BATCH = 14


def setup():
    global decoder, legalizer, data, order, fixed, cache
    decoder = m.VerifiedDecoder()
    legalizer = m.Legalizer(decoder.sizes, decoder.grid*decoder.step, decoder.step)
    order = np.arange(len(decoder.names), dtype=np.int64)
    fixed = np.empty((0, 3), dtype=np.int64)
    footprints = np.maximum(1, np.rint(decoder.sizes/decoder.step).astype(np.int64))
    data = (footprints, *decoder.data[1:])
    cache = OrderedDict()


def evaluate(guide):
    layout, decoded = m.decode_core(order, guide, fixed, *data)
    if not math.isfinite(decoded):
        return None, "decode_failed", None, None
    key = layout.tobytes()
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    raw = layout * decoder.step
    candidate = raw if legalizer.legal(raw) else legalizer.repair(layout, data[0])
    status = "lp_failed" if candidate is None else "legal"
    score = None if candidate is None else m.evaluate(decoder, candidate)
    movement = None if candidate is None else int(np.abs(raw-candidate).sum())
    result = (score, status, movement, candidate)
    cache[key] = result
    if len(cache)>512:
        cache.popitem(last=False)
    return result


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
                    base_mhpwl=580634,elapsed_seconds=perf_counter()-start,checkpoints=checkpoints)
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
