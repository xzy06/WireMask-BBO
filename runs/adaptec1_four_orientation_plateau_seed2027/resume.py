"""Run initialization and four-orientation EA to the established plateau."""
import csv
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "adaptec1_four_orientation_ea2000_seed2026"
sys.path.insert(0, str(PRIOR))
from run_ea import VerifiedDecoder, check_layout, decode, geometry

CURVE = OUT / "curve.csv"
LAYOUT = OUT / "layout.csv"
SUMMARY = OUT / "summary.json"
INIT_COUNT, INIT_SEED, EA_SEED = 20, 2024, 2027
CHECK_EVERY, FIRST_CHECK, WINDOW, THRESHOLD = 5000, 15000, 10000, 0.001


def read_curve(path):
    with path.open(newline="") as file:
        reader = csv.reader(file)
        return next(reader), list(reader)


def save_layout(decoder, xy, sizes, angles):
    pending = LAYOUT.with_suffix(".tmp")
    with pending.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["macro", "x", "y", "width", "height", "orientation_deg_ccw"])
        for i, name in enumerate(decoder.names):
            writer.writerow([name, *(xy[i] * decoder.step), *sizes[angles[i], i], angles[i] * 90])
    pending.replace(LAYOUT)


def run():
    decoder = VerifiedDecoder()
    sizes, footprints, offsets = geometry(decoder)
    _, starts, nets, _, *rest = decoder.data
    order = np.arange(len(decoder.names), dtype=np.int64)
    geometry_args = (footprints, starts, nets, offsets, *rest, 4)
    names = decoder.names
    init_random = random.Random(str(INIT_SEED))
    ea_random = random.Random(str(EA_SEED))
    best_guide = None
    header = ["phase", "attempt", "mhpwl", "best_mhpwl", "accepted", "macro_a", "macro_b"]
    if CURVE.exists():
        saved_header, rows = read_curve(CURVE)
        assert saved_header == header and len(rows) >= INIT_COUNT
        for row in rows[:INIT_COUNT]:
            proposed = np.array([divmod(init_random.randrange(decoder.grid**2), decoder.grid) for _ in order])
            if row[4] == "1":
                best_guide = proposed
    else:
        best = np.inf
        pending = CURVE.with_suffix(".tmp")
        with pending.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for attempt in range(1, INIT_COUNT + 1):
                proposed = np.array([divmod(init_random.randrange(decoder.grid**2), decoder.grid) for _ in order])
                xy, angles, score = decode(order, proposed, *geometry_args)
                keep = score < best
                if keep:
                    best, best_guide = score, proposed
                    check_layout(decoder, xy, angles, sizes, best)
                writer.writerow(["init", attempt, score if np.isfinite(score) else "",
                                 best, int(keep), "", ""])
        assert np.isfinite(best)
        pending.replace(CURVE)
        _, rows = read_curve(CURVE)

    initial = float(rows[INIT_COUNT - 1][3])
    history = [initial]
    accepted, last_accepted = 0, 0
    for attempt, row in enumerate(rows[INIT_COUNT:], 1):
        assert row[:2] == ["ea", str(attempt)]
        pair = ea_random.sample(range(len(order)), 2)
        assert row[5:7] == [names[i] for i in pair]
        if row[4] == "1":
            best_guide[pair] = best_guide[pair[::-1]]
            accepted += 1
            last_accepted = attempt
        history.append(float(row[3]))

    start_at = len(history) - 1
    xy, angles, best = decode(order, best_guide, *geometry_args)
    assert best == history[-1]
    check_layout(decoder, xy, angles, sizes, best)

    previous_checkpoints = [
        (attempt, (history[attempt-WINDOW] - history[attempt]) / history[attempt-WINDOW])
        for attempt in range(FIRST_CHECK, len(history), CHECK_EVERY)
    ]
    checkpoints = [
        dict(ea=attempt, mhpwl=history[attempt], window_gain_pct=gain * 100)
        for attempt, gain in previous_checkpoints
    ]
    failures = sum(not row[2] for row in rows[INIT_COUNT:])
    print(f"Resumed at EA {start_at}, best MHPWL {best:g}", flush=True)
    timer = perf_counter()
    attempt = start_at
    with CURVE.open("a", newline="") as file:
        writer = csv.writer(file)
        while not checkpoints or checkpoints[-1]["window_gain_pct"] >= THRESHOLD * 100:
            attempt += 1
            pair = ea_random.sample(range(len(order)), 2)
            proposed = best_guide.copy()
            proposed[pair] = proposed[pair[::-1]]
            candidate_xy, candidate_angles, candidate_score = decode(order, proposed, *geometry_args)
            keep = candidate_score < best
            legal = np.isfinite(candidate_score)
            failures += int(not legal)
            if keep:
                best, best_guide = candidate_score, proposed
                xy, angles = candidate_xy, candidate_angles
                accepted += 1
                last_accepted = attempt
            history.append(best)
            writer.writerow(["ea", attempt, candidate_score if legal else "", best, int(keep), *(names[i] for i in pair)])
            if attempt % 1000 == 0:
                file.flush()
                print(f"EA {attempt}, best MHPWL {best:g}, accepted {accepted}", flush=True)
            if attempt >= FIRST_CHECK and attempt % CHECK_EVERY == 0:
                reference = history[attempt - WINDOW]
                gain = (reference - best) / reference
                checkpoints.append(dict(ea=attempt, mhpwl=best, window_gain_pct=gain * 100))
                check_layout(decoder, xy, angles, sizes, best)
                save_layout(decoder, xy, sizes, angles)
                print(f"Plateau check {attempt}: last {WINDOW} gain {gain:.4%}", flush=True)

    check_layout(decoder, xy, angles, sizes, best)
    save_layout(decoder, xy, sizes, angles)
    result = dict(init_seed=INIT_SEED, ea_seed=EA_SEED, orientation_count=4, init_evaluations=INIT_COUNT,
                  initial_mhpwl=initial, resume_at=start_at, resume_mhpwl=history[start_at],
                  ea_evaluations=attempt, final_mhpwl=best, ea_accepted=accepted, ea_failures=failures,
                  last_accepted_at=last_accepted, window=WINDOW, threshold_pct=THRESHOLD * 100,
                  checkpoints=checkpoints, angles=np.bincount(angles, minlength=4).tolist(),
                  continuation_seconds=perf_counter() - timer)
    SUMMARY.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
    short = OUT.parent / "adaptec1_four_orientation_short" / f"{INIT_SEED}_{EA_SEED}_4angles_curve.csv"
    header, rows = read_curve(short)
    new_header, new_rows = read_curve(CURVE)
    assert header == new_header and rows == new_rows[:len(rows)]
    print("Verified against the paired short-run prefix", flush=True)
