"""Matched short runs comparing ceil against nearest-grid dimensions plus LP."""
import csv
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "adaptec1_mutation_seed2026_20000_matched"))
from compiled_replay import VerifiedDecoder, decode_core

SEEDS = (2026, 2027, 2028)
INIT = 25
EA = 80
MODES = ("ceil", "round_lp")


class Legalizer:
    def __init__(self, sizes, stop, step):
        self.sizes = sizes
        self.stop = stop
        self.step = step
        self.i, self.j = np.tril_indices(len(sizes), -1)
        self.coordinates = 2 * len(sizes)
        self.bounds = [(0, self.stop - int(w)) for w in sizes.flat] + [(0, None)] * self.coordinates
        self.objective = np.r_[np.zeros(self.coordinates), np.ones(self.coordinates)]

    def gaps(self, xy, sizes):
        i, j = self.i, self.j
        delta = xy[i] - xy[j]
        return np.column_stack((delta[:,0] - sizes[j,0], -delta[:,0] - sizes[i,0],
                                delta[:,1] - sizes[j,1], -delta[:,1] - sizes[i,1]))

    def legal(self, xy):
        return ((xy >= 0).all() and (xy + self.sizes <= self.stop).all()
                and (self.gaps(xy, self.sizes).max(axis=1) >= 0).all())

    def repair(self, grid_xy, footprints):
        target = grid_xy * self.step
        gaps = self.gaps(grid_xy, footprints)
        assert (gaps.max(axis=1) >= 0).all()
        direction = gaps.argmax(axis=1)
        axis = direction // 2
        forward = direction % 2 == 0
        first = np.where(forward, self.j, self.i)
        second = np.where(forward, self.i, self.j)
        left, right = 2*first+axis, 2*second+axis
        # Keep the 3D rule of one separation direction per pair. Drop an edge
        # when a two-edge path on that axis already imposes a stronger bound.
        keep = np.ones(len(first), dtype=bool)
        for dim in (0, 1):
            mask = axis == dim
            adj = np.zeros((len(target), len(target)), dtype=np.bool_)
            adj[first[mask], second[mask]] = True
            redundant = (adj @ adj)[first[mask], second[mask]]
            keep[mask] = ~redundant
        left, right = left[keep], right[keep]
        c = self.coordinates
        x = np.arange(c)
        columns = np.column_stack((np.r_[left, x, x], np.r_[right, c+x, c+x])).ravel()
        constraint_count = len(left) + 2*c
        values = np.column_stack((np.r_[np.ones(len(left)+c), -np.ones(c)],
                                  -np.ones(constraint_count))).ravel()
        matrix = coo_matrix((values, (np.repeat(np.arange(constraint_count), 2), columns)),
                            shape=(constraint_count, 2*c)).tocsc()
        rhs = np.r_[-self.sizes.ravel()[left], target.ravel(), -target.ravel()]
        result = linprog(self.objective, A_ub=matrix, b_ub=rhs, bounds=self.bounds, method="highs")
        if not result.success:
            return None
        # Integer separations and bounds admit integer optima in this LP.
        xy = np.rint(result.x[:c]).astype(np.int64).reshape(-1, 2)
        assert np.max(np.abs(xy.ravel()-result.x[:c]))<1e-5
        assert self.legal(xy)
        assert np.all((xy.ravel()[right]-xy.ravel()[left]) >= self.sizes.ravel()[left])
        return xy


def evaluate(decoder, xy):
    return float(decoder.official_hpwl(xy / decoder.step))


def run(decoder, legalizer, seed, mode, proposals, swaps):
    footprints = decoder.footprints if mode == "ceil" else np.maximum(
        1, np.rint(decoder.sizes/decoder.step).astype(np.int64))
    order = np.arange(len(footprints), dtype=np.int64)
    fixed = np.empty((0,3), dtype=np.int64)
    data = (footprints, *decoder.data[1:])
    best, guide, points = np.inf, None, None
    rows = []
    stage_best = {}
    start = perf_counter()
    for idx in range(INIT+EA):
        phase = "init" if idx < INIT else "ea"
        if phase == "init":
            proposed = proposals[idx]
        else:
            assert guide is not None
            a, b = swaps[idx - INIT]
            proposed = guide.copy()
            proposed[[a,b]] = proposed[[b,a]]
        grid_xy, decoded_score = decode_core(order, proposed, fixed, *data)
        # A failed decoder leaves some entries undefined.
        raw = grid_xy*decoder.step if np.isfinite(decoded_score) else None
        legal_before = raw is not None and legalizer.legal(raw)
        candidate = raw
        if raw is not None and not legal_before:
            assert mode == "round_lp"
            candidate = legalizer.repair(grid_xy, footprints)
        raw_score = evaluate(decoder, raw) if raw is not None else None
        score = evaluate(decoder, candidate) if candidate is not None else np.inf
        if score < best:
            best, guide, points = score, proposed, candidate
            accepted = True
        else:
            accepted = False
        rows.append(dict(phase=phase,trial=idx+1 if phase=="init" else idx-INIT+1,
                         decoded=raw is not None, legal_before=legal_before,
                         legal_after=candidate is not None, raw_mhpwl=raw_score,
                         mhpwl=score if np.isfinite(score) else None, best=best, accepted=accepted,
                         repair_l1=int(np.abs(candidate-raw).sum()) if candidate is not None else None))
        if phase == "ea" and (idx+1-INIT) % 100 == 0:
            print(mode, idx+1-INIT, best, round(perf_counter()-start, 2), flush=True)
        if idx+1 in (INIT, INIT+EA):
            stage_best[phase] = best
            assert points is not None and legalizer.legal(points)
    with (OUT/f"{mode}_{seed}_trace.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT/f"{mode}_{seed}_layout.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro","x","y","width","height"])
        writer.writerows((name,*xy,*wh) for name,xy,wh in zip(decoder.names,points,decoder.sizes))
    record = dict(mode=mode,seed=seed,init_best=stage_best["init"],final_best=stage_best["ea"],
                  occupancy=float(np.prod(footprints,axis=1).sum()/decoder.grid**2),
                  seconds=perf_counter()-start)
    for phase in ("init","ea"):
        rr = [row for row in rows if row["phase"]==phase]
        record[phase] = {key:int(sum(row[key] for row in rr))
                         for key in ("decoded","legal_before","legal_after","accepted")}
        record[phase]["trials"] = len(rr)
    print(json.dumps(record),flush=True)
    return record


def main():
    decoder = VerifiedDecoder()
    legalizer = Legalizer(decoder.sizes, decoder.grid*decoder.step, decoder.step)
    records = []
    for seed in SEEDS:
        rng = random.Random(str(seed))
        proposals = [np.array([divmod(rng.randrange(decoder.grid**2),decoder.grid)
                               for _ in decoder.names]) for _ in range(INIT)]
        swaps = [rng.sample(range(len(decoder.names)),2) for _ in range(EA)]
        for mode in MODES:
            records.append(run(decoder,legalizer,seed,mode,proposals,swaps))
    (OUT/"summary.json").write_text(json.dumps(records,indent=2))


if __name__ == "__main__":
    main()

