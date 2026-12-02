"""Compile the existing decoder's integer half-unit arithmetic and tie-breaking."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.append("D:/Anaconda/envs/torch_env/Lib/site-packages")
spec = importlib.util.spec_from_file_location("matched", HERE / "resume_matched.py")
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)


@njit(cache=True)
def place(i, x, y, occupied, placed, low, high, footprints, starts, nets, offsets, step):
    w, h = footprints[i]
    occupied[x:x+w, y:y+h] = 1
    placed[i, 0] = x
    placed[i, 1] = y
    for pin in range(starts[i], starts[i+1]):
        net = nets[pin]
        px = 2*x*step + offsets[pin, 0]
        py = 2*y*step + offsets[pin, 1]
        low[net, 0] = min(low[net, 0], px)
        low[net, 1] = min(low[net, 1], py)
        high[net, 0] = max(high[net, 0], px)
        high[net, 1] = max(high[net, 1], py)


@njit(cache=True)
def decode_core(order, guide, fixed, footprints, starts, nets, offsets, net_count, grid, step):
    occupied = np.zeros((grid, grid), dtype=np.int8)
    integral = np.zeros((grid+1, grid+1), dtype=np.int32)
    placed = np.empty_like(guide)
    low = np.full((net_count, 2), 1000000000, dtype=np.int64)
    high = np.full((net_count, 2), -1000000000, dtype=np.int64)
    cost_x, cost_y = np.empty(grid, dtype=np.int64), np.empty(grid, dtype=np.int64)
    for i, x, y in fixed:
        place(i, x, y, occupied, placed, low, high, footprints, starts, nets, offsets, step)
    for i in order:
        w, h = footprints[i]
        nx, ny = grid-w+1, grid-h+1
        cost_x[:nx] = 0
        cost_y[:ny] = 0
        for pin in range(starts[i], starts[i+1]):
            net = nets[pin]
            if low[net, 0] == 1000000000:
                continue
            for x in range(nx):
                px = 2*x*step + offsets[pin, 0]
                cost_x[x] += max(low[net, 0]-px, px-high[net, 0], 0)
            for y in range(ny):
                py = 2*y*step + offsets[pin, 1]
                cost_y[y] += max(low[net, 1]-py, py-high[net, 1], 0)
        gx, gy = guide[i]
        min_x = cost_x[:nx].min()
        min_y = cost_y[:ny].min()
        if 0 <= gx < nx and 0 <= gy < ny and cost_x[gx] == min_x and cost_y[gy] == min_y:
            if not occupied[gx:gx+w, gy:gy+h].any():
                place(i, gx, gy, occupied, placed, low, high, footprints, starts, nets, offsets, step)
                continue
        for x in range(grid):
            cumulative = 0
            for y in range(grid):
                cumulative += occupied[x, y]
                integral[x+1, y+1] = integral[x, y+1] + cumulative

        best_cost, best_distance = 1000000000, 1000000000
        best_x, best_y = -1, -1
        for x in range(nx):
            if cost_x[x] + min_y > best_cost:
                continue
            dx2 = (x-gx)**2
            for y in range(ny):
                cost = cost_x[x] + cost_y[y]
                distance = dx2 + (y-gy)**2
                if cost > best_cost or (cost == best_cost and distance >= best_distance):
                    continue
                area = integral[x+w, y+h] - integral[x, y+h] - integral[x+w, y] + integral[x, y]
                if area == 0:
                    best_cost, best_distance = cost, distance
                    best_x, best_y = x, y
        if best_x < 0:
            return placed, np.inf
        place(i, best_x, best_y, occupied, placed, low, high, footprints, starts, nets, offsets, step)

    return placed, (high-low).sum()/2.0


class VerifiedDecoder(matched.previous.Decoder):
    def __init__(self):
        super().__init__()
        starts = [0]
        nets, offsets = [], []
        for pins in self.pins:
            for net, px, py in pins:
                nets.append(net)
                offsets.append((int(2*px), int(2*py)))
            starts.append(len(nets))
        self.data = (self.footprints, np.array(starts, dtype=np.int64),
                     np.array(nets, dtype=np.int64), np.array(offsets, dtype=np.int64),
                     self.net_count, self.grid, self.step)
        self.calls = 0
        self.comparisons = 0
        self.reference_seconds = 0.0
        self.compiled_seconds = 0.0

    def decode(self, order, guide, fixed=()):
        self.calls += 1
        fixed_array = np.array([(i, xy[0], xy[1]) for i, xy in fixed], dtype=np.int64).reshape(-1, 3)
        start = time.perf_counter()
        actual, score = decode_core(np.asarray(order, dtype=np.int64), guide, fixed_array, *self.data)
        actual = None if np.isinf(score) else actual
        compiled_time = time.perf_counter() - start
        if self.calls <= 256 or self.calls % 500 == 0:
            start = time.perf_counter()
            expected, reference = super().decode(order, guide, fixed)
            self.reference_seconds += time.perf_counter() - start
            self.compiled_seconds += compiled_time if self.calls > 1 else 0.0
            assert score == reference and np.array_equal(actual, expected), (self.calls, score, reference)
            self.comparisons += 1
            if self.comparisons in (64, 128, 256):
                print("MATCHED", self.comparisons, self.reference_seconds, self.compiled_seconds, flush=True)
        return actual, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=matched.CHECKPOINTS)
    args = parser.parse_args()
    matched.OUT = HERE / "converged"
    matched.OUT.mkdir(exist_ok=True)
    snap = HERE / "convergence_checkpoint" / args.method
    if snap.exists():
        s = json.loads((snap / f"{args.method}_2026_summary.json").read_text())
        matched.CHECKPOINTS[args.method] = (snap, s["attempts"])
    matched.previous.Decoder = VerifiedDecoder
    matched.run(args.method)
