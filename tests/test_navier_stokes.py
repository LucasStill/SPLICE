"""CPU end-to-end test of the Navier-Stokes pipeline on a tiny fake dataset (about 3 minutes).

    pytest tests/test_navier_stokes.py
"""
import glob
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import make_fake_ns  # noqa: E402


def run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("ns")
    make_fake_ns.make(str(d / "data"))
    run("navier_stokes.train_network", "--train-h5", str(d / "data/trajectories_gpu0.h5"),
        "--test-h5", str(d / "data/trajectories_gpu1.h5"), "--out", str(d / "net"), "--iters", "2", "--warmup", "1",
        "--batch-size", "2", "--pool", "1", "--eval-every", "2", "--eval-n", "1", "--max-k", "2")
    return d


@pytest.mark.parametrize("arm", ["coupled", "pure"])
def test_discover_then_score(work, arm):
    out = work / f"disc_{arm}"
    extra = ["--reseed", "--select", "heldout", "--pool", str(work / "data/pool.json")] if arm == "coupled" \
        else ["--select", "last"]
    run("navier_stokes.discover", "--network", str(work / "net/ckpt.pt"), "--data-dir", str(work / "data"),
        "--arm", arm, *extra, "--out-dir", str(out), "--res", "64", "--n-atoms", "4", "--rounds", "4",
        "--theta-iters", "1", "--batch", "2", "--n-heldout", "2")
    summary = json.load(open(out / "discover_s0.json"))
    assert len(summary["rounds"]) == 4 and len(glob.glob(str(out / "library_r*.pt"))) == 4
    lib = torch.load(out / "library_s0.pt", weights_only=False)
    assert lib["atoms"].shape == (4, 4) and torch.isfinite(lib["atoms"]).all()
    if arm == "pure":
        assert summary["selected_round"] == 3
    run("navier_stokes.score", "--library", str(out / "library_s0.pt"), "--network", str(work / "net/ckpt.pt"),
        "--data-dir", str(work / "data"), "--res", "64", "--n-ns-ics", "4", "--n-rep", "1",
        "--viscosities", "2", "3", "--out", str(work / f"score_{arm}.json"))
    s = json.load(open(work / f"score_{arm}.json"))
    assert set(s["per_viscosity"]) == {"2", "3"} and s["mean"] == s["mean"]


def test_build_supervised(work):
    run("navier_stokes.build_supervised", "--network", str(work / "net/ckpt.pt"), "--train-h5",
        str(work / "data/trajectories_gpu0.h5"), "--res", "64", "--out", str(work / "sup.pt"))
    assert torch.load(work / "sup.pt", weights_only=False)["atoms"].shape == (17, 4)


def test_persistence(work):
    run("navier_stokes.score", "--persistence", "--data-dir", str(work / "data"), "--res", "64", "--n-ns-ics", "4",
        "--n-rep", "1", "--viscosities", "2", "--out", str(work / "persistence.json"))
    assert json.load(open(work / "persistence.json"))["mean"] > 0


def test_shipped_libraries():
    for row, n in (("supervised", 3), ("pure_mixtures", 10), ("coupled_flows", 10)):
        files = sorted(glob.glob(os.path.join(ROOT, "navier_stokes", "libraries", row, "*.pt")))
        assert len(files) == n
        for f in files:
            atoms = torch.load(f, weights_only=False)["atoms"]
            assert atoms.shape[1] == 4 and torch.isfinite(atoms).all()
    pool = json.load(open(os.path.join(ROOT, "navier_stokes", "libraries", "coupled_discovery_pool.json")))
    assert pool["n_entries"] == len(pool["entries"]) == 6872
