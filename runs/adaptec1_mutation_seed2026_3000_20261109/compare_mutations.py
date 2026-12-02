"""Compare four (1+1)-EA mutations from the saved adaptec1 initialization."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
ORIGINAL = RUN.parent / "adaptec1_EA_init100_swap200_seed2023_20261104_194228"
sys.path.insert(0, str(ROOT))
from place_db import PlaceDB
from utils import cal_hpwl, rank_macros, greedy_placer_with_init_coordinate
from common import grid_setting

CHECKPOINT = RUN.parent / "adaptec1_mutation_seed2026_1000_20261109"
METHODS = ("order_swap", "anchor_suffix")
CHECKPOINT_ATTEMPTS = 1000
SEEDS = ("2026",)
BUDGET = 3000


class Decoder:
    def __init__(self):
        os.chdir(ROOT)
        self.db = PlaceDB("adaptec1")
        self.names = rank_macros(self.db)
        cfg = grid_setting["adaptec1"]
        self.grid, self.step = cfg["grid_num"], cfg["grid_size"]
        self.sizes = np.array([[self.db.node_info[n]["x"], self.db.node_info[n]["y"]]
                               for n in self.names])
        self.footprints = (self.sizes + self.step - 1) // self.step
        indices = {name: i for i, name in enumerate(self.names)}
        self.pins = [[] for _ in self.names]
        for net, entry in enumerate(self.db.net_info.values()):
            for name, pin in entry["nodes"].items():
                i = indices[name]
                offset = self.sizes[i] / 2 + [pin["x_offset"], pin["y_offset"]]
                assert np.all(offset * 2 == np.rint(offset * 2))
                self.pins[i].append((net, *offset))
        self.net_count = len(self.db.net_info)
        self.axis = np.arange(self.grid) * self.step

    def legal(self, occupied, i):
        """Rectangle sums for every possible lower-left grid coordinate."""
        w, h = self.footprints[i]
        integral = np.zeros((self.grid+1, self.grid+1), dtype=np.int32)
        integral[1:, 1:] = occupied.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
        return (integral[w:, h:] - integral[:-w, h:]
                - integral[w:, :-h] + integral[:-w, :-h]) == 0

    def occupy(self, occupied, i, xy):
        x, y = xy
        w, h = self.footprints[i]
        region = occupied[x:x+w, y:y+h]
        if x < 0 or y < 0 or region.shape != (w, h) or region.any():
            raise ValueError(f"Illegal fixed macro {self.names[i]} at {xy}")
        region[:] = True

    def decode(self, order, guide, fixed=()):
        """WireMask evaluation with optional already placed macros."""
        occupied = np.zeros((self.grid, self.grid), dtype=bool)
        placed = np.empty_like(guide)
        lows = np.full((self.net_count, 2), np.inf)
        highs = np.full((self.net_count, 2), -np.inf)

        def commit(i, xy):
            self.occupy(occupied, i, xy)
            placed[i] = xy
            x, y = xy * self.step
            for net, px, py in self.pins[i]:
                low = lows[net]
                high = highs[net]
                low[0], low[1] = min(low[0], x+px), min(low[1], y+py)
                high[0], high[1] = max(high[0], x+px), max(high[1], y+py)

        for i, xy in fixed:
            commit(i, xy)
        for i in order:
            allowed = self.legal(occupied, i)
            if not allowed.any():
                return None, math.inf
            nx, ny = allowed.shape
            cost_x, cost_y = np.zeros(nx), np.zeros(ny)
            for net, px, py in self.pins[i]:
                if not np.isfinite(lows[net, 0]):
                    continue
                x, y = self.axis[:nx]+px, self.axis[:ny]+py
                cost_x += np.maximum(np.maximum(lows[net, 0]-x, x-highs[net, 0]), 0)
                cost_y += np.maximum(np.maximum(lows[net, 1]-y, y-highs[net, 1]), 0)
            gx, gy = guide[i]
            # Unconnected/already unconstrained macros can land at their guide directly.
            if 0 <= gx < nx and 0 <= gy < ny and allowed[gx, gy]:
                if cost_x[gx] == cost_x.min() and cost_y[gy] == cost_y.min():
                    commit(i, guide[i])
                    continue
            cost = cost_x[:, None] + cost_y[None, :]
            cost[~allowed] = np.inf
            xs, ys = np.where(cost == cost.min())
            k = np.argmin((xs-gx)**2 + (ys-gy)**2)
            commit(i, np.array([xs[k], ys[k]]))
        return placed, float((highs-lows).sum())

    def official_hpwl(self, layout):
        centers = layout*self.step + self.sizes/2
        placed = {n: {"center_loc_x": x, "center_loc_y": y}
                  for n,(x,y) in zip(self.names,centers)}
        return cal_hpwl(placed, self.db)

    def initial_state(self):
        base = ORIGINAL/"result/EA_swap_only"
        with (base/"curve/adaptec1_seed_2023.csv").open(newline="") as f:
            trials = [r for r in csv.reader(f) if len(r) >= 2]
        best = min(range(100), key=lambda i: float(trials[i][0]))
        assert best == 56 and abs(float(trials[best][0])-54.3-639100) < 1e-5
        init_end, swap_first = float(trials[99][1]), float(trials[100][1])
        saved = {}
        with (base/"placement/adaptec1_seed_2023.csv").open(newline="") as f:
            active = False
            for row in csv.reader(f):
                if len(row) == 1:
                    active = init_end <= float(row[0]) < swap_first
                elif active and len(row) == 3:
                    name, x, y = row
                    saved[name] = (float(x)-452, float(y)-452)
        assert len(saved) == len(self.names)
        layout = (np.array([saved[n] for n in self.names])/self.step).astype(int)
        assert np.array_equal(layout*self.step, [saved[n] for n in self.names])
        rng = random.Random("2023")
        for _ in range(best+1):
            guide = np.array([divmod(rng.randrange(self.grid**2), self.grid)
                              for _ in self.names])
        return layout, guide

    def anchor(self, rng, order, layout):
        k = rng.randrange(len(order))
        i = order[k]
        prefix = [(j, layout[j]) for j in order[:k]]
        occupied = np.zeros((self.grid,self.grid), dtype=bool)
        for j,xy in prefix:
            self.occupy(occupied,j,xy)
        valid = self.legal(occupied,i)
        x,y = layout[i]
        valid[x,y] = False
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            return None
        xy = np.array(divmod(int(candidates[rng.randrange(len(candidates))]), valid.shape[1]))
        return k, i, xy, prefix


def restore_checkpoint(decoder, method, seed, layout, guide, order, rng):
    """Advance the proposal RNG through the saved trace and restore accepted states."""
    checkpoint_curve = CHECKPOINT/f"{method}_{seed}_curve.csv"
    with checkpoint_curve.open(newline="") as f:
        previous = list(csv.DictReader(f))
    assert len(previous) == CHECKPOINT_ATTEMPTS
    best = decoder.official_hpwl(layout)
    for row in previous:
        if method == "order_swap":
            x,y = rng.sample(range(len(order)),2)
            assert (row["macro_a"], row["macro_b"]) == (decoder.names[order[x]], decoder.names[order[y]])
            if row["accepted"] == "1":
                order[x],order[y] = order[y],order[x]
        else:
            proposal = decoder.anchor(rng, order, layout)
            if proposal is None:
                assert row["status"] == "no_anchor" and row["accepted"] == "0"
                continue
            k,i,xy,prefix = proposal
            assert row["macro_a"] == decoder.names[i]
            assert list(xy) == [int(row["anchor_x_grid"]), int(row["anchor_y_grid"])]
            if row["accepted"] == "1":
                layout,score = decoder.decode(order[k+1:],layout,prefix+[(i,xy)])
                assert score == float(row["best_mhpwl"])
                best = score
    with (CHECKPOINT/f"{method}_{seed}_layout.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    indices = {name:i for i,name in enumerate(decoder.names)}
    assert order == [indices[row["macro"]] for row in saved]
    checkpoint_layout = np.empty_like(guide)
    for row in saved:
        i = indices[row["macro"]]
        xy = np.array([float(row["internal_x"]),float(row["internal_y"])])
        assert np.all(xy % decoder.step == 0)
        checkpoint_layout[i] = xy/decoder.step
    if method == "anchor_suffix":
        assert np.array_equal(layout,checkpoint_layout)
    best = decoder.official_hpwl(checkpoint_layout)
    assert best == float(previous[-1]["best_mhpwl"])
    print("RESTORED", method, len(previous), best, flush=True)
    return checkpoint_layout,best,previous


def run_seed(seed):
    decoder = Decoder()
    starting_layout, starting_guide = decoder.initial_state()
    order0 = list(range(len(decoder.names)))
    reconstructed, hpwl = decoder.decode(order0, starting_guide)
    assert hpwl == 639100 and np.array_equal(reconstructed,starting_layout)
    results = []
    for method in METHODS:
        rng = random.Random(seed)
        for _ in range(100*len(order0)):
            rng.randrange(decoder.grid**2)
        order = order0.copy()
        guide = starting_guide.copy()
        layout,best,previous = restore_checkpoint(decoder,method,seed,starting_layout.copy(),guide,order,rng)
        checkpoint = json.loads((CHECKPOINT/f"{method}_{seed}_summary.json").read_text())
        assert checkpoint["attempts"] == CHECKPOINT_ATTEMPTS and checkpoint["final_mhpwl"] == best
        accepted = checkpoint["accepted"]
        infeasible = checkpoint["infeasible"]
        unchanged = checkpoint["unchanged"]
        replayed = sum(int(row["replayed_macros"]) for row in previous)
        checkpoint_seconds = checkpoint["seconds"]
        resumed_at = time.perf_counter()
        start = resumed_at - checkpoint_seconds
        outfile = RUN/f"{method}_{seed}_curve.csv"
        with outfile.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["attempt","candidate_mhpwl","best_mhpwl","accepted",
                             "status","replayed_macros","elapsed_seconds","macro_a","macro_b","anchor_x_grid","anchor_y_grid"])
            writer.writerows(list(row.values()) for row in previous)
            f.flush()
            for attempt in range(CHECKPOINT_ATTEMPTS+1,BUDGET+1):
                new_order, new_guide = order,guide
                a = b = ax = ay = ""
                replay_count = 0
                if method == "coordinate_swap":
                    a,b = rng.sample(order0,2)
                    new_guide = guide.copy()
                    new_guide[[a,b]] = new_guide[[b,a]]
                    replay_count = len(order)
                    candidate,score = decoder.decode(order,new_guide)
                elif method == "order_swap":
                    x,y = rng.sample(range(len(order)),2)
                    a,b = order[x],order[y]
                    new_order = order.copy()
                    new_order[x],new_order[y] = new_order[y],new_order[x]
                    replay_count = len(order)
                    candidate,score = decoder.decode(new_order,guide)
                else:
                    anchor = decoder.anchor(rng,order,layout)
                    if anchor is None:
                        candidate,score = None,math.inf
                    else:
                        k,a,xy,prefix = anchor
                        ax,ay = xy
                        if method == "anchor_full":
                            pending = [j for j in order if j != a]
                            fixed = [(a,xy)]
                        else:
                            pending = order[k+1:]
                            fixed = prefix+[(a,xy)]
                        replay_count = len(pending)
                        candidate,score = decoder.decode(pending,layout,fixed)
                        if candidate is not None:
                            assert np.array_equal(candidate[a],xy)
                            if method == "anchor_suffix":
                                assert np.array_equal(candidate[order[:k]],layout[order[:k]])
                replayed += replay_count
                keep = score < best
                if candidate is None:
                    infeasible += 1
                    status = "no_anchor" if replay_count==0 and a=="" else "decode_failed"
                elif np.array_equal(candidate,layout):
                    unchanged += 1
                    status = "unchanged"
                else:
                    status = "evaluated"
                if keep:
                    layout,best,order,guide = candidate,score,new_order,new_guide
                    accepted += 1
                writer.writerow([attempt,score if math.isfinite(score) else "",best,int(keep),
                                 status,replay_count,round(time.perf_counter()-start,5),
                                 decoder.names[a] if a!="" else "",decoder.names[b] if b!="" else "",ax,ay])
                f.flush()
                if attempt % 200 == 0:
                    print(seed,method,attempt,best,flush=True)
        occupied = np.zeros((decoder.grid,decoder.grid),dtype=bool)
        for i,xy in enumerate(layout):
            decoder.occupy(occupied,i,xy)
        assert decoder.official_hpwl(layout) == best
        with (RUN/f"{method}_{seed}_layout.csv").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["macro","internal_x","internal_y","width","height","order"])
            for rank,i in enumerate(order,1):
                writer.writerow([decoder.names[i],*(layout[i]*decoder.step),*decoder.sizes[i],rank])
        result = dict(seed=seed,method=method,initial_mhpwl=hpwl,final_mhpwl=best,
                      improvement_pct=100*(hpwl-best)/hpwl,accepted=accepted,
                      infeasible=infeasible,unchanged=unchanged,attempts=BUDGET,
                      mean_replayed_macros=replayed/BUDGET,seconds=time.perf_counter()-start,
                      additional_seconds=time.perf_counter()-resumed_at,checkpoint_attempts=CHECKPOINT_ATTEMPTS)
        results.append(result)
        (RUN/f"{method}_{seed}_summary.json").write_text(json.dumps(result,indent=2))
    return results


def verify_decoder():
    decoder = Decoder()
    layout,guide = decoder.initial_state()
    order = list(range(len(decoder.names)))
    record = {n:{"loc_x":int(x),"loc_y":int(y)}
              for n,(x,y) in zip(decoder.names,guide)}
    official,_ = greedy_placer_with_init_coordinate(decoder.names,decoder.db,decoder.grid,decoder.step,record)
    expected = np.array([[official[n]["loc_x"],official[n]["loc_y"]] for n in decoder.names])
    actual,score = decoder.decode(order,guide)
    assert np.array_equal(layout,expected) and np.array_equal(actual,expected)
    assert score == decoder.official_hpwl(expected) == 639100
    # Pinning an existing prefix and replaying unchanged guidance must reconstruct the same state.
    cut = 280
    actual,score = decoder.decode(order[cut:],guide,[(i,layout[i]) for i in order[:cut]])
    assert np.array_equal(actual,layout) and score==639100
    print("VERIFIED: official initialization layout, exact score, and unchanged prefix replay",flush=True)


if __name__=="__main__":
    verify_decoder()
    if "--verify" not in sys.argv:
        all_results=[]
        with ProcessPoolExecutor(max_workers=1) as pool:
            tasks=[pool.submit(run_seed,seed) for seed in SEEDS]
            for task in as_completed(tasks):
                all_results.extend(task.result())
        all_results.sort(key=lambda x:(METHODS.index(x["method"]),x["seed"]))
        (RUN/"summary.json").write_text(json.dumps(all_results,indent=2))
        print("COMPLETE",flush=True)
