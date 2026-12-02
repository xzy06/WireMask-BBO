"""Continue each existing local replay trajectory until its 10k-window gain is <0.1%."""
import argparse
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "adaptec1_local_replay_seed2026_1000_20261112"
spec = importlib.util.spec_from_file_location("short_run", PREVIOUS / "compare_local_replay.py")
short = importlib.util.module_from_spec(spec)
spec.loader.exec_module(short)


def save_checkpoint(mode, decoder, layout, record):
    with (OUT / f"{mode}_layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["macro", "internal_x", "internal_y", "width", "height"])
        writer.writerows([name, *(xy * decoder.step), *size]
                         for name, xy, size in zip(decoder.names, layout, decoder.sizes))
    dest = OUT / f"{mode}_summary.json"
    pending = dest.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2))
    pending.replace(dest)


def run(mode):
    decoder = short.baseline.Decoder()
    layout, _ = decoder.initial_state()
    short.verify_layout(decoder, layout, 639100)
    with (PREVIOUS / f"{mode}_curve.csv").open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    assert len(previous) == 1000
    with (PREVIOUS / f"{mode}_layout.csv").open(newline="") as stream:
        old_layout = {r["macro"]: (int(float(r["internal_x"])), int(float(r["internal_y"])))
                      for r in csv.DictReader(stream)}

    rng = random.Random("2026")
    for _ in range(100 * len(layout)):
        rng.randrange(decoder.grid**2)
    draw = np.random.default_rng(2026)
    best = 639100.0
    checkpoints = {0: best}
    accepted = infeasible = unchanged = replayed = last_accept = 0
    start = time.perf_counter()
    accepted_layouts = []
    with (OUT / f"{mode}_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(previous[0]))
        writer.writeheader()
        for attempt in itertools.count(1):
            selected = short.select_local(layout, rng)
            fixed_ids = sorted(set(range(len(layout))) - set(selected))
            fixed = [(i, layout[i]) for i in fixed_ids]
            if mode == "local_greedy":
                candidate, score = decoder.decode(selected, layout, fixed)
            else:
                candidate, score = short.decode_probabilistic(decoder, layout, selected, fixed, draw)

            replayed += len(selected)
            keep = score < best
            if candidate is None:
                assert not keep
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
                last_accept = attempt
                accepted_layouts.append((layout.copy(), best))
            row = dict(attempt=attempt, candidate_mhpwl=score if np.isfinite(score) else "",
                       best_mhpwl=best, accepted=int(keep), status=status,
                       replayed_macros=len(selected), elapsed_seconds=time.perf_counter() - start,
                       replay_order=" ".join(decoder.names[i] for i in selected))
            if attempt <= 1000:
                old = previous[attempt - 1]
                assert all(str(value) == old[key] for key, value in row.items()
                           if key != "elapsed_seconds"), (attempt, row, old)
            writer.writerow(row)
            if attempt == 1000:
                assert np.array_equal(layout * decoder.step, [old_layout[n] for n in decoder.names])
                checkpoints[attempt] = best
                print(mode, "first 1000 verified", best, flush=True)
            if attempt % 1000 == 0:
                stream.flush()
            if attempt % 5000:
                continue

            checkpoints[attempt] = best
            gain = None
            if attempt >= 15000:
                reference = checkpoints[attempt - 10000]
                gain = 100 * (reference - best) / reference
            stopped = gain is not None and gain < 0.1
            for accepted_layout, score in accepted_layouts:
                short.verify_layout(decoder, accepted_layout, score)
            accepted_layouts.clear()
            short.verify_layout(decoder, layout, best)
            record = dict(method=mode, seed="2026", attempts=attempt, final_mhpwl=best,
                          checkpoints=checkpoints, accepted=accepted, infeasible=infeasible,
                          unchanged=unchanged, mean_replayed_macros=replayed/attempt,
                          last_accepted_at=last_accept, window_10000_gain_pct=gain,
                          stopped=stopped)
            save_checkpoint(mode, decoder, layout, record)
            print(json.dumps(record), flush=True)
            if stopped:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["local_greedy", "local_probability"])
    run(parser.parse_args().mode)

