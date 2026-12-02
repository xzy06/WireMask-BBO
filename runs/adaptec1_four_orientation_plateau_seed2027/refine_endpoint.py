"""Apply the fixed-separation Kim LP to the saved four-orientation EA endpoint."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "adaptec1_fixed_topology_hpwl_refinement"))
from refine import separations, solve_axis
from resume import VerifiedDecoder, geometry


def measure(decoder, positions, sizes, angles, extent):
    assert (positions >= 0).all() and (positions + sizes <= extent).all()
    i, j = np.tril_indices(len(positions), -1)
    overlap = ((positions[i] < positions[j] + sizes[j]) &
               (positions[j] < positions[i] + sizes[i]))
    assert not overlap.all(axis=1).any()
    pins_by_net = [[] for _ in range(decoder.net_count)]
    for index, pins in enumerate(decoder.pins):
        cx, cy = positions[index] + sizes[index] / 2
        w, h = decoder.sizes[index]
        for net, px, py in pins:
            dx, dy = px - w / 2, py - h / 2
            u, v = ((dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx))[angles[index]]
            pins_by_net[net].append((cx + u, cy + v))
    return float(sum(np.ptp(pins, axis=0).sum() for pins in pins_by_net))


def main():
    ea_summary = json.loads((OUT / "summary.json").read_text())
    with (OUT / "layout.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = list(reader)

    decoder = VerifiedDecoder()
    names = [r["macro"] for r in rows]
    assert names == list(decoder.names)
    initial = np.array([[int(r["x"]), int(r["y"])] for r in rows])
    angles = np.array([int(r["orientation_deg_ccw"]) // 90 for r in rows])
    assert [int(r["orientation_deg_ccw"]) for r in rows] == (90 * angles).tolist()
    assert np.isin(angles, [0, 1, 2, 3]).all()
    rotated_sizes, _, rotated_offsets = geometry(decoder)
    indices = np.arange(len(rows))
    sizes = rotated_sizes[angles, indices]
    assert np.array_equal(sizes, [[int(r["width"]), int(r["height"])] for r in rows])
    extent = decoder.grid * decoder.step
    before = measure(decoder, initial, sizes, angles, extent)
    assert before == ea_summary["final_mhpwl"]

    _, starts, nets, *_ = decoder.data
    owner = np.repeat(indices, np.diff(starts))
    offsets = rotated_offsets[angles[owner], np.arange(len(owner))] / 2
    start = perf_counter()
    axis, first, second = separations(initial, sizes)
    solutions, objective = [], 0.0
    for dim in range(2):
        mask = axis == dim
        coordinates, cost = solve_axis(initial, sizes, dim, first[mask], second[mask],
                                       owner, nets, offsets[:, dim], decoder.net_count, extent, None)
        solutions.append(coordinates)
        objective += cost
    elapsed = perf_counter() - start
    output = np.column_stack(solutions)
    assert (output[second, axis] - output[first, axis] >= sizes[first, axis]).all()
    after = measure(decoder, output, sizes, angles, extent)
    assert np.isclose(after, objective, rtol=0, atol=1e-6) and after <= before

    with (OUT / "kim_lp_layout.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row, (x, y) in zip(rows, output, strict=True):
            writer.writerow(dict(row, x=x, y=y))
    summary = dict(ea_evaluations=ea_summary["ea_evaluations"], init_seed=ea_summary["init_seed"],
                   ea_seed=ea_summary["ea_seed"], before_mhpwl=before, after_mhpwl=after,
                   decrease_pct=100*(before-after)/before, lp_objective=objective,
                   canvas=[extent, extent], fixed_separations=len(axis),
                   moved_macros=int((output != initial).any(axis=1).sum()),
                   max_axis_move=int(np.abs(output-initial).max()), seconds=elapsed)
    (OUT / "kim_lp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
