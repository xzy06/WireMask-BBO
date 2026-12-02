"""EA-only adaptec1 comparison using the saved 639100-MHPWL parent."""
import csv
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np

OUT = Path(__file__).resolve().parent
BASELINE = OUT.parent / "adaptec1_mutation_seed2026_1000_20261109"
spec = importlib.util.spec_from_file_location("baseline", BASELINE / "compare_mutations.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def select_local(layout, rng):
    center = rng.randrange(len(layout))
    distances = ((layout - layout[center]) ** 2).sum(axis=1)
    nearest = [int(i) for i in np.argsort(distances, kind="stable") if i != center][:11]
    chosen = [center, *rng.sample(nearest, rng.randint(4, 7))]
    rng.shuffle(chosen)
    return chosen


def decode_probabilistic(decoder, layout, selected, fixed, rng):
    """Same strict masks and pin boxes as the greedy decoder, with softmax selection."""
    occupied = np.zeros((decoder.grid, decoder.grid), dtype=bool)
    placed = layout.copy()
    low = np.full((decoder.net_count, 2), np.inf)
    high = np.full((decoder.net_count, 2), -np.inf)

    def commit(i, xy):
        decoder.occupy(occupied, i, xy)
        placed[i] = xy
        x, y = xy * decoder.step
        for net, px, py in decoder.pins[i]:
            low[net, 0] = min(low[net, 0], x + px)
            low[net, 1] = min(low[net, 1], y + py)
            high[net, 0] = max(high[net, 0], x + px)
            high[net, 1] = max(high[net, 1], y + py)

    for i, xy in fixed:
        commit(i, xy)
    for i in selected:
        legal = decoder.legal(occupied, i)
        xs, ys = np.nonzero(legal)
        if not xs.size:
            return None, np.inf
        nx, ny = legal.shape
        cost_x, cost_y = np.zeros(nx), np.zeros(ny)
        for net, px, py in decoder.pins[i]:
            if not np.isfinite(low[net, 0]):
                continue
            x, y = decoder.axis[:nx] + px, decoder.axis[:ny] + py
            cost_x += np.maximum(np.maximum(low[net, 0] - x, x - high[net, 0]), 0)
            cost_y += np.maximum(np.maximum(low[net, 1] - y, y - high[net, 1]), 0)
        costs = (cost_x[xs] + cost_y[ys]) / decoder.step
        weights = np.exp(costs.min() - costs)
        k = rng.choice(xs.size, p=weights / weights.sum())
        commit(i, np.array([xs[k], ys[k]]))
    return placed, float((high - low).sum())


def verify_layout(decoder, layout, score):
    occupied = np.zeros((decoder.grid, decoder.grid), dtype=bool)
    for i, xy in enumerate(layout):
        decoder.occupy(occupied, i, xy)
    assert decoder.official_hpwl(layout) == score


def run(decoder, initial, mode, budget):
    rng = random.Random("2026")
    for _ in range(100 * len(initial)):
        rng.randrange(decoder.grid**2)
    draw = np.random.default_rng(2026)
    layout, best = initial.copy(), 639100.0
    accepted = infeasible = unchanged = replayed = 0
    accepted_layouts = []
    curve = OUT / f"{mode}_curve.csv"
    start = time.perf_counter()
    with curve.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["attempt", "candidate_mhpwl", "best_mhpwl", "accepted",
                         "status", "replayed_macros", "elapsed_seconds", "replay_order"])
        for attempt in range(1, budget + 1):
            selected = select_local(layout, rng)
            fixed_ids = sorted(set(range(len(layout))) - set(selected))
            fixed = [(i, layout[i]) for i in fixed_ids]
            if mode == "local_greedy":
                candidate, score = decoder.decode(selected, layout, fixed)
            else:
                candidate, score = decode_probabilistic(decoder, layout, selected, fixed, draw)
            replayed += len(selected)
            keep = score < best
            if candidate is None:
                infeasible += 1
                status = "decode_failed"
            else:
                assert np.array_equal(layout[fixed_ids], candidate[fixed_ids])
                same = np.array_equal(layout, candidate)
                unchanged += same
                status = "unchanged" if same else "evaluated"
            if keep:
                layout, best = candidate, score
                accepted += 1
                accepted_layouts.append((layout.copy(), best))
            writer.writerow([attempt, score if np.isfinite(score) else "", best, int(keep),
                             status, len(selected), time.perf_counter() - start,
                             " ".join(decoder.names[i] for i in selected)])
            if attempt % 200 == 0:
                stream.flush()
                print(mode, attempt, best, flush=True)
    seconds = time.perf_counter() - start
    for accepted_layout, score in accepted_layouts:
        verify_layout(decoder, accepted_layout, score)
    verify_layout(decoder, layout, best)
    with (OUT / f"{mode}_layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro", "internal_x", "internal_y", "width", "height"])
        writer.writerows([name, *(xy * decoder.step), *size]
                         for name, xy, size in zip(decoder.names, layout, decoder.sizes))
    return dict(method=mode, seed="2026", attempts=budget, initial_mhpwl=639100.0,
                final_mhpwl=best, accepted=accepted, infeasible=infeasible,
                unchanged=unchanged, mean_replayed_macros=replayed / budget,
                seconds=seconds, improvement_pct=100 * (639100 - best) / 639100)


if __name__ == "__main__":
    decoder = baseline.Decoder()
    initial, _ = decoder.initial_state()
    verify_layout(decoder, initial, 639100)
    results = [run(decoder, initial, mode, 1000)
               for mode in ("local_greedy", "local_probability")]
    prior = json.loads((BASELINE / "comparison_summary.json").read_text())["methods"]
    for row in prior:
        assert row["attempts"] == 1000 and row["initial_mhpwl"] == 639100 and row["seed"] == "2026"
    (OUT / "comparison_summary.json").write_text(json.dumps(prior + results, indent=2))
    print(json.dumps(results, indent=2))
