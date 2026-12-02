import csv
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
SHORT = OUT.parent / "adaptec1_rounding_lp_short_20261118"
spec = importlib.util.spec_from_file_location("rounding", OUT / "rounding_long.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.OUT = OUT
m.EA = 1000


def read_trace(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(mode):
    seed = 2026
    decoder = m.VerifiedDecoder()
    legalizer = m.Legalizer(decoder.sizes, decoder.grid * decoder.step, decoder.step)
    rng = random.Random(str(seed))
    proposals = [np.array([divmod(rng.randrange(decoder.grid**2), decoder.grid)
                           for _ in decoder.names]) for _ in range(m.INIT)]
    swaps = [rng.sample(range(len(decoder.names)), 2) for _ in range(m.EA)]
    record = m.run(decoder, legalizer, seed, mode, proposals, swaps)
    old = read_trace(SHORT / f"{mode}_{seed}_trace.csv")
    new = read_trace(OUT / f"{mode}_{seed}_trace.csv")
    assert len(old) == 105 and old == new[:len(old)]
    assert len(new) == m.INIT + m.EA
    record["checkpoints"] = {n: float(new[m.INIT+n-1]["best"])
                             for n in (0, 80, 200, 400, 600, 800, 1000)}
    (OUT / f"{mode}_summary.json").write_text(json.dumps(record, indent=2))
    print("Verified exact short-run prefix", mode, record["checkpoints"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
