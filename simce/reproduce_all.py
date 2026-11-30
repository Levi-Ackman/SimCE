import argparse
import subprocess
import sys
from pathlib import Path

from .evaluate import MAIN, MODELS, VARIANTS

PACKAGE = Path(__file__).resolve().parents[1]


def step(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True, cwd=PACKAGE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--private", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    a = p.parse_args()
    a.raw, a.data, a.weights, a.runs = (x.resolve() for x in (a.raw, a.data, a.weights, a.runs))
    step("simce.prepare_data", "--raw", a.raw, "--out", a.data, *(["--private", a.private.resolve()] if a.private else []))
    step("simce.foundation", "--fetch", "--weights", a.weights)
    cells = [(d, m, None) for d in MAIN for m in MODELS] + [(d, "SimCE", v) for d in MAIN for v in VARIANTS if v != "S0B0"]
    cells += [("private", m, None) for m in MODELS] if a.private else []
    for dataset, model, variant in cells:
        step("simce.train", "--dataset", dataset, "--model", model, *(["--variant", variant] if variant else []),
             "--data", a.data, "--weights", a.weights, "--runs", a.runs)
    step("simce.train", "--time", "--data", a.data, "--weights", a.weights, "--runs", a.runs)
    step("simce.evaluate", "--runs", a.runs)
