"""Resume three adaptec1 EA trajectories from verified, matched checkpoints."""
import argparse
import csv
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import time

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
BASE = RUNS / "adaptec1_mutation_seed2026_1000_20261109"
CHECKPOINTS = {
    "coordinate_swap": (BASE, 1000),
    "order_swap": (RUNS / "adaptec1_order_swap_seed2026_9000_20261110", 9000),
    "anchor_suffix": (RUNS / "adaptec1_anchor_suffix_seed2026_12000_20261109", 12000),
}
spec = importlib.util.spec_from_file_location("previous", BASE / "compare_mutations.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify_layout(decoder, layout, score):
    occupied = np.zeros((decoder.grid, decoder.grid), dtype=bool)
    for i, xy in enumerate(layout):
        decoder.occupy(occupied, i, xy)
    assert decoder.official_hpwl(layout) == score


def proposal(decoder, method, rng, order, layout, guide, evaluate=True):
    new_order, new_guide = order, guide
    if method == "coordinate_swap":
        a, b = rng.sample(order, 2)
        new_guide = guide.copy()
        new_guide[[a, b]] = new_guide[[b, a]]
        if evaluate:
            candidate, score = decoder.decode(order, new_guide)
        else:
            candidate, score = None, math.inf
        return candidate, score, new_order, new_guide, len(order), decoder.names[a], decoder.names[b], "", ""
    if method == "order_swap":
        x, y = rng.sample(range(len(order)), 2)
        a, b = order[x], order[y]
        new_order = order.copy()
        new_order[x], new_order[y] = new_order[y], new_order[x]
        if evaluate:
            candidate, score = decoder.decode(new_order, guide)
        else:
            candidate, score = None, math.inf
        return candidate, score, new_order, new_guide, len(order), decoder.names[a], decoder.names[b], "", ""
    anchor = decoder.anchor(rng, order, layout)
    if anchor is None:
        return None, math.inf, order, guide, 0, "", "", "", ""
    k, a, xy, prefix = anchor
    pending = order[k + 1:]
    if evaluate:
        candidate, score = decoder.decode(pending, layout, prefix + [(a, xy)])
        if candidate is not None:
            assert np.array_equal(candidate[a], xy)
            assert np.array_equal(candidate[order[:k]], layout[order[:k]])
    else:
        candidate, score = None, math.inf
    return candidate, score, order, guide, len(pending), decoder.names[a], "", int(xy[0]), int(xy[1])


def restore(decoder, method, rng, layout, guide, order, rows, saved):
    best = 639100.0
    for attempt, row in enumerate(rows, 1):
        assert int(row["attempt"]) == attempt
        keep = row["accepted"] == "1"
        candidate, score, next_order, next_guide, count, a, b, ax, ay = proposal(
            decoder, method, rng, order, layout, guide, evaluate=keep)
        assert (row["macro_a"], row["macro_b"], row["anchor_x_grid"], row["anchor_y_grid"]) == (a, b, str(ax), str(ay)), attempt
        assert int(row["replayed_macros"]) == count
        if keep:
            assert candidate is not None and score < best
            layout, best, order, guide = candidate, score, next_order, next_guide
        assert best == float(row["best_mhpwl"]), attempt
    indices = {name: i for i, name in enumerate(decoder.names)}
    assert order == [indices[row["macro"]] for row in saved]
    for row in saved:
        xy = layout[indices[row["macro"]]] * decoder.step
        assert tuple(xy) == (float(row["internal_x"]), float(row["internal_y"]))
    verify_layout(decoder, layout, best)
    return layout, best, order, guide


def save(decoder, stem, layout, order, record):
    path = OUT / f"{stem}_layout.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["macro", "internal_x", "internal_y", "width", "height", "order"])
        writer.writerows([decoder.names[i], *(layout[i] * decoder.step), *decoder.sizes[i], rank]
                         for rank, i in enumerate(order, 1))
    tmp.replace(path)
    path = OUT / f"{stem}_summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def run(method):
    stem = f"{method}_2026"
    checkpoint, count = CHECKPOINTS[method]
    rows = read_csv(checkpoint / f"{stem}_curve.csv")
    reference = read_csv(BASE / f"{stem}_curve.csv")
    assert len(rows) == count and len(reference) == 1000
    for a, b in zip(rows, reference):
        assert all(a[k] == b[k] for k in a if k != "elapsed_seconds")
    checkpoint_summary = json.loads((checkpoint / f"{stem}_summary.json").read_text())
    assert checkpoint_summary["initial_mhpwl"] == 639100 and checkpoint_summary["seed"] == "2026"
    decoder = previous.Decoder()
    layout, guide = decoder.initial_state()
    order = list(range(len(layout)))
    verify_layout(decoder, layout, 639100)
    rng = random.Random("2026")
    for _ in range(100 * len(layout)):
        rng.randrange(decoder.grid**2)
    layout, best, order, guide = restore(decoder, method, rng, layout, guide, order, rows,
                                        read_csv(checkpoint / f"{stem}_layout.csv"))
    assert best == checkpoint_summary["final_mhpwl"]
    print("RESTORED", method, count, best, flush=True)
    accepted = sum(row["accepted"] == "1" for row in rows)
    infeasible = sum(not row["candidate_mhpwl"] for row in rows)
    unchanged = sum(row["status"] == "unchanged" for row in rows)
    replayed = sum(int(row["replayed_macros"]) for row in rows)
    last_accept = max(int(row["attempt"]) for row in rows if row["accepted"] == "1")
    prior_seconds = checkpoint_summary["seconds"]
    start = time.perf_counter()
    checkpoints = {0: 639100.0}
    checkpoints.update({int(row["attempt"]): float(row["best_mhpwl"])
                        for row in rows if int(row["attempt"]) % 5000 == 0})
    for n in range(15000, count+1, 5000):
        assert 100*(checkpoints[n-10000]-checkpoints[n])/checkpoints[n-10000] >= 0.1
    with (OUT / f"{stem}_curve.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        for attempt in itertools.count(count + 1):
            candidate, score, new_order, new_guide, n, a, b, ax, ay = proposal(
                decoder, method, rng, order, layout, guide)
            replayed += n
            keep = score < best
            if candidate is None:
                infeasible += 1
                status = "no_anchor" if not a else "decode_failed"
            elif np.array_equal(candidate, layout):
                unchanged += 1
                status = "unchanged"
            else:
                status = "evaluated"
            if keep:
                layout, best, order, guide = candidate, score, new_order, new_guide
                accepted += 1
                last_accept = attempt
            elapsed = time.perf_counter() - start
            writer.writerow(dict(attempt=attempt, candidate_mhpwl=score if math.isfinite(score) else "",
                                 best_mhpwl=best, accepted=int(keep), status=status, replayed_macros=n,
                                 elapsed_seconds=round(prior_seconds + elapsed, 5), macro_a=a, macro_b=b,
                                 anchor_x_grid=ax, anchor_y_grid=ay))
            if attempt % 100 == 0:
                f.flush()
            if attempt % 5000 == 0:
                checkpoints[attempt] = best
            gain = None
            if attempt >= 15000 and attempt % 5000 == 0:
                reference_score = checkpoints[attempt-10000]
                gain = 100*(reference_score-best)/reference_score
            stopped = gain is not None and gain < 0.1
            if attempt % 1000 == 0:
                verify_layout(decoder, layout, best)
                record = dict(method=method, seed="2026", initial_mhpwl=639100.0, attempts=attempt,
                              checkpoint_attempts=count, final_mhpwl=best, accepted=accepted,
                              infeasible=infeasible, unchanged=unchanged, last_accepted_at=last_accept,
                              mean_replayed_macros=replayed / attempt, prior_seconds=prior_seconds,
                              additional_seconds=elapsed, seconds=prior_seconds + elapsed,
                              checkpoints=checkpoints, window_10000_gain_pct=gain, stopped=stopped)
                save(decoder, stem, layout, order, record)
                print(json.dumps(record), flush=True)
            if stopped:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=CHECKPOINTS)
    run(parser.parse_args().method)
