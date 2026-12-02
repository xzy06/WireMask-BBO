"""Continue the exact accepted coordinate state of the official seed-2026 run."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from compare_mutations import Decoder, RUN

SOURCE = RUN.parent / "adaptec1_EA_paper1000min_seed2026_20261104_223918"
NEW_ATTEMPTS = 1477
SEED = "2026"


def recover(decoder):
    with (SOURCE/"result/EA_swap_only/curve/adaptec1_seed_2026.csv").open(newline="") as f:
        rows = [row for row in csv.reader(f) if len(row) >= 2]
    status = json.loads((SOURCE/"status.json").read_text())
    assert len(rows) == status["total_evaluations"] == 10623
    assert all(row[2] == "init" for row in rows[:100])
    scores = [float(row[0]) for row in rows]
    best_init = min(range(100), key=scores.__getitem__)
    rng = random.Random(SEED)
    order = list(range(len(decoder.names)))
    for i in range(100):
        generated = [divmod(rng.randrange(decoder.grid**2),decoder.grid) for _ in order]
        if i == best_init:
            guide = np.array(generated)
    expected_init = round(scores[best_init] - 54.3)
    initial_layout,initial_score = decoder.decode(order,guide)
    assert initial_score == expected_init == 639224
    raw_best = scores[best_init]
    accepted = 0
    for raw in scores[100:]:
        a,b = rng.sample(order,2)
        if raw < raw_best:
            guide[[a,b]] = guide[[b,a]]
            raw_best = raw
            accepted += 1
    layout,best = decoder.decode(order,guide)
    assert best == round(raw_best-54.3) == status["best_verified_hpwl"]
    with (SOURCE/"final_report/best_macro_placement.csv").open(newline="") as f:
        saved = {v["macro"]: (float(v["internal_x"]),float(v["internal_y"]))
                 for v in csv.DictReader(f)}
    assert len(saved) == len(order) and np.array_equal(layout*decoder.step,[saved[n] for n in decoder.names])
    assert decoder.official_hpwl(layout) == best
    print("RESTORED",len(rows)-100,"swaps",accepted,"accepted",best,"all positions verified",flush=True)
    return order,rng,guide,layout,best,len(rows)-100,accepted,initial_score


def main():
    decoder = Decoder()
    order,rng,guide,layout,best,previous,old_accepted,initial = recover(decoder)
    resume_score = best
    curve = RUN/"coordinate_swap_2026_continuation_curve.csv"
    with curve.open(newline="") as f:
        saved = list(csv.DictReader(f))
    assert 0 <= len(saved) < NEW_ATTEMPTS and previous+NEW_ATTEMPTS+100 == 12100
    accepted = infeasible = unchanged = 0
    for i,row in enumerate(saved,1):
        assert int(row["attempt"]) == previous+i
        a,b = rng.sample(order,2)
        assert (row["macro_a"],row["macro_b"]) == (decoder.names[a],decoder.names[b])
        if row["accepted"] == "1":
            guide[[a,b]] = guide[[b,a]]
            accepted += 1
        infeasible += row["status"] == "decode_failed"
        unchanged += row["status"] == "unchanged"
    layout,best = decoder.decode(order,guide)
    assert best == (float(saved[-1]["best_mhpwl"]) if saved else resume_score)
    carried_seconds = float(saved[-1]["elapsed_seconds"]) if saved else 0.0
    start = time.perf_counter()-carried_seconds
    print("TARGET",previous+NEW_ATTEMPTS,"swaps; retained",len(saved),"new records; remaining",NEW_ATTEMPTS-len(saved),flush=True)
    with curve.open("a",newline="") as f:
        writer = csv.writer(f)
        for step in range(len(saved)+1,NEW_ATTEMPTS+1):
            a,b = rng.sample(order,2)
            trial = guide.copy()
            trial[[a,b]] = trial[[b,a]]
            candidate,score = decoder.decode(order,trial)
            if candidate is None:
                infeasible += 1
                status = "decode_failed"
            elif np.array_equal(candidate,layout):
                unchanged += 1
                status = "unchanged"
            else:
                status = "evaluated"
            keep = score < best
            if keep:
                guide,layout,best = trial,candidate,score
                accepted += 1
            writer.writerow([previous+step,score if math.isfinite(score) else "",best,int(keep),
                             status,len(order),round(time.perf_counter()-start,5),decoder.names[a],decoder.names[b]])
            f.flush()
            if step % 200 == 0 or step == NEW_ATTEMPTS:
                print(SEED,"coordinate_swap",previous+step,best,flush=True)
    elapsed = time.perf_counter()-start
    occupied = np.zeros((decoder.grid,decoder.grid),dtype=bool)
    for i,xy in enumerate(layout):
        decoder.occupy(occupied,i,xy)
    assert decoder.official_hpwl(layout) == best
    with (RUN/"coordinate_swap_2026_layout.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["macro","internal_x","internal_y","width","height","order"])
        for rank,i in enumerate(order,1):
            writer.writerow([decoder.names[i],*(layout[i]*decoder.step),*decoder.sizes[i],rank])
    (RUN/"coordinate_swap_2026_summary.json").write_text(json.dumps({
        "method":"coordinate_swap","seed":SEED,"initial_mhpwl":initial,
        "checkpoint_attempts":previous,"checkpoint_mhpwl":resume_score,
        "additional_attempts":NEW_ATTEMPTS,"attempts":previous+NEW_ATTEMPTS,
        "final_mhpwl":best,"accepted":old_accepted+accepted,"additional_accepted":accepted,
        "additional_infeasible":infeasible,"additional_unchanged":unchanged,
        "additional_seconds":elapsed,"seconds_per_additional_attempt":elapsed/NEW_ATTEMPTS
    },indent=2))
    print("COORDINATE COMPLETE",best,round(elapsed,2),flush=True)


if __name__=="__main__":
    main()
