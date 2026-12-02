"""Verify and summarize the three independent four-orientation trajectories."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "adaptec1_four_orientation_plateau_seed2026"))
from refine_endpoint import VerifiedDecoder, measure, separations
from resume import geometry

SEEDS = ((2023, 2026), (2024, 2027), (2025, 2028))


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def verify_layouts(decoder, run, record, lp):
    pre, post = (read_csv(run / name) for name in ("layout.csv", "kim_lp_layout.csv"))
    fields = ("macro", "width", "height", "orientation_deg_ccw")
    assert [[r[k] for k in fields] for r in pre] == [[r[k] for k in fields] for r in post]
    assert [r["macro"] for r in pre] == list(decoder.names)
    p, q = (np.array([[int(r["x"]), int(r["y"])] for r in rows]) for rows in (pre, post))
    sizes = np.array([[int(r["width"]), int(r["height"])] for r in pre])
    degrees = np.array([int(r["orientation_deg_ccw"]) for r in pre])
    assert np.isin(degrees, [0, 90, 180, 270]).all()
    angles = degrees // 90
    oriented_sizes, _, _ = geometry(decoder)
    assert np.array_equal(sizes, oriented_sizes[angles, np.arange(len(pre))])
    assert (p % decoder.step == 0).all()
    assert np.bincount(angles, minlength=4).tolist() == record["angles"]
    extent = decoder.grid * decoder.step
    assert lp["canvas"] == [extent, extent]
    axis, first, second = separations(p, sizes)
    assert (q[second, axis] - q[first, axis] >= sizes[first, axis]).all()
    assert measure(decoder, p, sizes, angles, extent) == record["final_mhpwl"] == lp["before_mhpwl"]
    assert measure(decoder, q, sizes, angles, extent) == lp["after_mhpwl"] == lp["lp_objective"]


def collect(decoder, init_seed, ea_seed):
    run = RUNS / f"adaptec1_four_orientation_plateau_seed{ea_seed}"
    record = json.loads((run / "summary.json").read_text())
    lp = json.loads((run / "kim_lp_summary.json").read_text())
    for stats in (record, lp):
        assert (stats["init_seed"], stats["ea_seed"]) == (init_seed, ea_seed)
        assert stats["ea_evaluations"] == record["ea_evaluations"]
    assert record["orientation_count"] == 4 and record["init_evaluations"] == 20
    curve = read_csv(run / "curve.csv")
    short = read_csv(RUNS / "adaptec1_four_orientation_short" / f"{init_seed}_{ea_seed}_4angles_curve.csv")
    assert len(short) == 100 and curve[:len(short)] == short
    init, ea = curve[:20], curve[20:]
    assert len(ea) == record["ea_evaluations"]
    best = np.inf
    accepted = []
    for phase, rows in (("init", init), ("ea", ea)):
        for n, row in enumerate(rows, 1):
            assert row["phase"] == phase and int(row["attempt"]) == n
            score = float(row["mhpwl"]) if row["mhpwl"] else np.inf
            keep = score < best
            assert int(row["accepted"]) == int(keep)
            if keep:
                best = score
                if phase == "ea":
                    accepted.append(n)
            assert float(row["best_mhpwl"]) == best
    history = [float(init[-1]["best_mhpwl"]), *(float(r["best_mhpwl"]) for r in ea)]
    assert history[0] == record["initial_mhpwl"] and history[-1] == record["final_mhpwl"]
    assert len(accepted) == record["ea_accepted"] and accepted[-1] == record["last_accepted_at"]
    assert sum(not row["mhpwl"] for row in ea) == record["ea_failures"]
    checks = record["checkpoints"]
    assert [r["ea"] for r in checks] == list(range(15000, len(history), 5000))
    assert checks[-1]["ea"] == len(ea)
    for check in checks:
        n = check["ea"]
        gain = 100 * (history[n-10000] - history[n]) / history[n-10000]
        assert check["mhpwl"] == history[n] and np.isclose(gain, check["window_gain_pct"])
        assert (gain < 0.1) == (n == len(ea))
    verify_layouts(decoder, run, record, lp)
    data = dict(
        init_seed=init_seed, ea_seed=ea_seed, init_evaluations=20,
        initial_mhpwl=int(history[0]), ea_evaluations=len(ea), ea_final_mhpwl=int(history[-1]),
        ea_gain_pct=100*(history[0]-history[-1])/history[0],
        ea_accepted=len(accepted), ea_failures=record["ea_failures"],
        last_improvement=accepted[-1], final_10000_gain_pct=checks[-1]["window_gain_pct"],
        lp_final_mhpwl=int(lp["after_mhpwl"]), lp_gain_pct=lp["decrease_pct"],
        total_gain_pct=100*(history[0]-lp["after_mhpwl"])/history[0], lp_seconds=lp["seconds"],
    )
    return data, history


def main():
    decoder = VerifiedDecoder()
    pairs = [collect(decoder, *seeds) for seeds in SEEDS]
    rows = [data for data, _ in pairs]
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (OUT / "trajectories.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ea_evaluations", *(f"best_mhpwl_{i}_{e}" for i, e in SEEDS)])
        for n in range(max(len(history) for _, history in pairs)):
            writer.writerow([n, *(int(history[n]) if n < len(history) else "" for _, history in pairs)])

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    for ((data, history), color) in zip(pairs, ("#17588D", "#A84919", "#24735C")):
        ax.step(range(len(history)), history, where="post", color=color, linewidth=1.8,
                label=f'{data["init_seed"]} / {data["ea_seed"]}')
        n = data["ea_evaluations"]
        target = data["lp_final_mhpwl"]
        ax.plot([n, n], [history[-1], target], linestyle="--", linewidth=1.1, color=color)
        ax.scatter([n], [target], marker="D", s=40, edgecolors=color, facecolors="white", zorder=4)
    ax.scatter([], [], marker="D", s=40, edgecolors="#444444", facecolors="white", label="Endpoint Kim LP")
    ax.set(title="adaptec1 four-orientation WireMask-BBO", xlabel="EA evaluations", ylabel="Best macro HPWL")
    ax.xaxis.set_major_locator(MultipleLocator(5000))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlim(left=0)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(title="Initialization seed / EA seed", loc="upper right", frameon=False)
    fig.savefig(OUT / "trajectories.png", dpi=200)
    for data in rows:
        print(json.dumps(data))
    print("Verified full traces, stopping criteria, rotation preservation, layout legality, and pin MHPWL")


if __name__ == "__main__":
    main()
