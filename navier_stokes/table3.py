"""Reproduce Table 3 from the shipped libraries.

  python -m navier_stokes.table3 --networks DIR --released NOS/last.ckpt --data-dir DATA --out-dir results/table3

DIR holds our three networks, as r256_s{0,1,2}.pt or r256_s{0,1,2}/ckpt.pt; library seed s is scored on
network s % 3.
Rows: persistence, supervised library (built with labels), label-free discovery on pure mixtures and on
coupled flows, and the released NOS network with its per-viscosity codebook.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = ["supervised", "pure_mixtures", "coupled_flows"]


def run(args, out):
    if not os.path.exists(out):
        subprocess.run([sys.executable, "-m", "navier_stokes.score", *args, "--out", out], check=True,
                       cwd=os.path.dirname(HERE))
    return json.load(open(out))["mean"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--networks", default="checkpoints/navier_stokes")
    p.add_argument("--released", default=None, help="released NOS checkpoint (optional rows)")
    p.add_argument("--data-dir", default="data/disco-ns")
    p.add_argument("--out-dir", default="results/table3")
    p.add_argument("--rows", nargs="+", default=ROWS + ["persistence", "nos"])
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    table = {}
    if "persistence" in a.rows:
        table["persistence"] = [run(["--persistence", "--data-dir", a.data_dir],
                                    os.path.join(a.out_dir, "persistence.json"))]
    if "nos" in a.rows and a.released:
        table["nos_per_viscosity"] = [run(["--released", a.released, "--data-dir", a.data_dir],
                                          os.path.join(a.out_dir, "nos_per_viscosity.json"))]
    for row in [r for r in ROWS if r in a.rows]:
        vals = []
        for lib in sorted(glob.glob(os.path.join(HERE, "libraries", row, "*_s*.pt")),
                          key=lambda x: int(re.search(r"_s(\d+)\.pt$", x).group(1))):
            s = int(re.search(r"_s(\d+)\.pt$", lib).group(1))
            net = os.path.join(a.networks, f"r256_s{s % 3}.pt")
            if not os.path.exists(net):                       # train_network.py layout: runs/r256_s0/ckpt.pt
                net = os.path.join(a.networks, f"r256_s{s % 3}", "ckpt.pt")
            if not os.path.exists(net):
                print(f"skip {os.path.basename(lib)}: network r256_s{s % 3} not in {a.networks}")
                continue
            vals.append(run(["--library", lib, "--network", net, "--data-dir", a.data_dir],
                            os.path.join(a.out_dir, f"{row}_s{s}.json")))
        table[row] = vals
    print(f"{'row':20s} {'mean':>8s} {'std':>8s}  n")
    for row, v in table.items():
        if not v:
            continue
        print(f"{row:20s} {np.mean(v):8.4f} {np.std(v, ddof=1) if len(v) > 1 else 0:8.4f}  {len(v)}")
    json.dump(table, open(os.path.join(a.out_dir, "table3.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
