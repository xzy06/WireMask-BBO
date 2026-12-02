"""Replay the saved probability phase, then apply coordinate swaps until plateau."""
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
SOURCE = RUNS / "adaptec1_local_replay_seed2026_1000_20261112"
sys.path.insert(0, str(RUNS / "adaptec1_mutation_seed2026_20000_matched"))
from compiled_replay import VerifiedDecoder, matched
matched.OUT = OUT

spec = importlib.util.spec_from_file_location("local_short", SOURCE / "compare_local_replay.py")
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


def run():
    decoder = VerifiedDecoder()
    layout, _ = decoder.initial_state()
    order = list(range(len(layout)))
    best = 639100.0
    matched.verify_layout(decoder, layout, best)
    rng = random.Random("2026")
    for _ in range(100 * len(layout)):
        rng.randrange(decoder.grid**2)
    draw = np.random.default_rng(2026)
    saved_rows = matched.read_csv(SOURCE / "local_probability_curve.csv")
    saved_layout = matched.read_csv(SOURCE / "local_probability_layout.csv")
    assert len(saved_rows) == 1000
    checkpoints = {0: best}
    accepted = {"local_probability": 0, "coordinate_swap": 0}
    failures = unchanged = last_accepted = 0
    start = time.perf_counter()
    with (OUT / "hybrid_curve.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["attempt", "phase", "candidate_mhpwl", "best_mhpwl",
                         "accepted", "status", "replayed_macros", "elapsed_seconds", "perturbed_macros"])
        for attempt in itertools.count(1):
            if attempt <= 1000:
                phase = "local_probability"
                selected = local.select_local(layout, rng)
                fixed = [(i, layout[i]) for i in order if i not in selected]
                candidate, score = local.decode_probabilistic(decoder, layout, selected, fixed, draw)
                replayed = len(selected)
                names = " ".join(decoder.names[i] for i in selected)
            else:
                phase = "coordinate_swap"
                a, b = rng.sample(order, 2)
                proposed = guide.copy()
                proposed[[a, b]] = proposed[[b, a]]
                candidate, score = decoder.decode(order, proposed)
                replayed = len(order)
                names = f"{decoder.names[a]} {decoder.names[b]}"
            keep = score < best
            if candidate is None:
                failures += 1
                status = "decode_failed"
            elif np.array_equal(candidate, layout):
                unchanged += 1
                status = "unchanged"
            else:
                status = "evaluated"
            if keep:
                layout, best = candidate, score
                if phase == "coordinate_swap":
                    guide = proposed
                accepted[phase] += 1
                last_accepted = attempt
            candidate_score = score if np.isfinite(score) else ""
            if phase == "local_probability":
                expected = saved_rows[attempt - 1]
                assert (str(candidate_score),str(best),str(int(keep)),status,names) == (
                    expected["candidate_mhpwl"],expected["best_mhpwl"],expected["accepted"],
                    expected["status"],expected["replay_order"]), attempt
            writer.writerow([attempt, phase, candidate_score, best, int(keep), status, replayed,
                             time.perf_counter()-start, names])
            if attempt == 1000:
                assert [row["macro"] for row in saved_layout] == decoder.names
                saved_coords = [[float(row["internal_x"]), float(row["internal_y"])] for row in saved_layout]
                assert np.array_equal(layout*decoder.step, saved_coords) and best == 598015
                guide = layout.copy()
                checkpoints[attempt] = best
                print("VERIFIED probability phase and transferred parent", best, flush=True)
            if attempt % 5000 == 0:
                checkpoints[attempt] = best
            gain = None
            if attempt >= 15000 and attempt % 5000 == 0:
                old = checkpoints[attempt-10000]
                gain = 100*(old-best)/old
            stopped = gain is not None and gain < 0.1
            if attempt % 1000 == 0:
                f.flush()
                matched.verify_layout(decoder, layout, best)
                record = dict(method="probability_then_coordinate", seed="2026", switch_after=1000,
                              initial_mhpwl=639100, final_mhpwl=best, attempts=attempt, checkpoints=checkpoints,
                              window_10000_gain_pct=gain, accepted_by_phase=accepted,
                              accepted=sum(accepted.values()), infeasible=failures, unchanged=unchanged,
                              last_accepted_at=last_accepted, stopped=stopped)
                matched.save(decoder, "hybrid", layout, order, record)
                print(json.dumps(record), flush=True)
            if stopped:
                return


if __name__ == "__main__":
    run()

