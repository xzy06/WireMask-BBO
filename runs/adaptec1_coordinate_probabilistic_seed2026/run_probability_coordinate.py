"""Coordinate-swap EA with full probabilistic WireMask decoding on strict masks."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from numba import njit

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "adaptec1_mutation_seed2026_20000_matched"))
from compiled_replay import VerifiedDecoder, matched, place

matched.OUT = OUT


@njit(cache=True)
def draw_legal(occupied, integral, w, h, cx, cy, u):
    """Draw from separable exponential weights conditioned on rectangle legality."""
    grid = occupied.shape[0]
    nx, ny = len(cx), len(cy)
    # Independent axis draws give the desired product weights. Rejection
    # conditions on legality. An exhaustive conditional draw handles tight masks.
    wx = np.exp(cx.min()-cx).cumsum()
    wy = np.exp(cy.min()-cy).cumsum()
    for k in range(0, 16, 2):
        x = np.searchsorted(wx, u[k]*wx[-1], side="right")
        y = np.searchsorted(wy, u[k+1]*wy[-1], side="right")
        if not occupied[x:x+w, y:y+h].any():
            return x, y

    for x in range(grid):
        cumulative = 0
        for y in range(grid):
            cumulative += occupied[x, y]
            integral[x+1, y+1] = integral[x, y+1] + cumulative

    row_min = np.full(nx, np.inf)
    row_total = np.zeros(nx)
    for x in range(nx):
        for y in range(ny):
            area = integral[x+w, y+h] - integral[x, y+h] - integral[x+w, y] + integral[x, y]
            if area == 0:
                cost = cy[y]
                if cost < row_min[x]:
                    row_total[x] = row_total[x]*np.exp(cost-row_min[x]) + 1.0
                    row_min[x] = cost
                else:
                    row_total[x] += np.exp(row_min[x]-cost)
    total_min = (row_min+cx).min()
    if np.isinf(total_min):
        return -1, -1
    cum = (row_total*np.exp(total_min-(row_min+cx))).cumsum()
    x = np.searchsorted(cum, u[16]*cum[-1], side="right")
    threshold = u[17]*row_total[x]
    accum = 0.0
    last = -1
    for y in range(ny):
        area = integral[x+w, y+h] - integral[x, y+h] - integral[x+w, y] + integral[x, y]
        if area == 0:
            last = y
            accum += np.exp(row_min[x]-cy[y])
            if accum > threshold:
                return x, y
    return x, last


@njit(cache=True)
def decode_probability(guide, uniforms, footprints, starts, nets, offsets, net_count, grid, step):
    occupied = np.zeros((grid, grid), dtype=np.int8)
    integral = np.zeros((grid+1, grid+1), dtype=np.int32)
    placed = np.empty_like(guide)
    low = np.full((net_count, 2), 1000000000, dtype=np.int64)
    high = np.full((net_count, 2), -1000000000, dtype=np.int64)
    cx, cy = np.empty(grid), np.empty(grid)
    for i in range(len(guide)):
        w, h = footprints[i]
        nx, ny = grid-w+1, grid-h+1
        cx[:nx] = 0.0
        cy[:ny] = 0.0
        for pin in range(starts[i], starts[i+1]):
            net = nets[pin]
            if low[net, 0] == 1000000000:
                continue
            for x in range(nx):
                px = 2*x*step + offsets[pin, 0]
                cx[x] += max(low[net, 0]-px, px-high[net, 0], 0)
            for y in range(ny):
                py = 2*y*step + offsets[pin, 1]
                cy[y] += max(low[net, 1]-py, py-high[net, 1], 0)
        gx, gy = guide[i]
        for x in range(nx):
            cx[x] = cx[x]/(2*step) + 0.25*abs(x-gx)
        for y in range(ny):
            cy[y] = cy[y]/(2*step) + 0.25*abs(y-gy)
        x, y = draw_legal(occupied, integral, w, h, cx[:nx], cy[:ny], uniforms[i])
        if x < 0:
            return placed, np.inf
        place(i, x, y, occupied, placed, low, high, footprints, starts, nets, offsets, step)
    return placed, (high-low).sum()/2.0


def verify_sampler():
    occupied = np.zeros((3, 3), dtype=np.int8)
    occupied[0, 1] = 1
    occupied[2, 2] = 1
    integral = np.zeros((4, 4), dtype=np.int32)
    cx = np.array([0.0, 0.6, 1.2])
    cy = np.array([0.3, 1.0, 2.2])
    weights = np.exp(-cx[:, None]-cy[None, :])*(occupied==0)
    expected = weights/weights.sum()
    rng = np.random.default_rng(314)
    for force_fallback in (False, True):
        count = np.zeros_like(occupied, dtype=int)
        for u in rng.random((20000, 18)):
            if force_fallback:
                # Both axes choose (0, 1), which is blocked.
                u[:16:2] = 0
                u[1:16:2] = 0.75
            x, y = draw_legal(occupied, integral, 1, 1, cx, cy, u)
            count[x, y] += 1
        assert (count[occupied==1]==0).all()
        assert np.max(np.abs(count/20000-expected))<0.015
    full = np.ones_like(occupied)
    assert draw_legal(full, integral, 1, 1, cx, cy, rng.random(18))==(-1,-1)
    print("VERIFIED categorical probabilities, strict masks, and empty-mask failure", flush=True)


def run():
    verify_sampler()
    decoder = VerifiedDecoder()
    layout, guide = decoder.initial_state()
    best = 639100.0
    matched.verify_layout(decoder, layout, best)
    order = list(range(len(layout)))
    rng = random.Random("2026")
    for _ in range(100*len(layout)):
        rng.randrange(decoder.grid**2)
    draw = np.random.default_rng(2026)
    checkpoints = {0: best}
    accepted = infeasible = unchanged = last_accepted = 0
    start = time.perf_counter()
    with (OUT/"probability_coordinate_curve.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["attempt", "candidate_mhpwl", "best_mhpwl", "accepted",
                         "status", "elapsed_seconds", "macro_a", "macro_b"])
        for attempt in itertools.count(1):
            a, b = rng.sample(order, 2)
            proposed = guide.copy()
            proposed[[a, b]] = proposed[[b, a]]
            uniforms = draw.random((len(order),18))
            candidate, score = decode_probability(proposed, uniforms, *decoder.data)
            keep = score < best
            if not np.isfinite(score):
                infeasible += 1
                status = "decode_failed"
            elif np.array_equal(candidate, layout):
                unchanged += 1
                status = "unchanged"
            else:
                status = "evaluated"
            if keep:
                matched.verify_layout(decoder, candidate, score)
                layout, best, guide = candidate, score, proposed
                accepted += 1
                last_accepted = attempt
            writer.writerow([attempt,score if np.isfinite(score) else "",best,int(keep),status,
                             time.perf_counter()-start,decoder.names[a],decoder.names[b]])
            if attempt==1000 or attempt%5000==0:
                checkpoints[attempt] = best
            gain = None
            if attempt>=15000 and attempt%5000==0:
                old = checkpoints[attempt-10000]
                gain = 100*(old-best)/old
            stopped = gain is not None and gain<0.1
            if attempt%1000==0:
                f.flush()
                matched.verify_layout(decoder, layout, best)
                record = dict(method="coordinate_swap_probabilistic_decoder",seed="2026",initial_mhpwl=639100,
                              final_mhpwl=best,attempts=attempt,checkpoints=checkpoints,
                              window_10000_gain_pct=gain,accepted=accepted,infeasible=infeasible,
                              unchanged=unchanged,last_accepted_at=last_accepted,stopped=stopped,
                              guidance_weight=0.25)
                matched.save(decoder,"probability_coordinate",layout,order,record)
                print(json.dumps(record),flush=True)
            if stopped:
                return


if __name__=="__main__":
    run()
