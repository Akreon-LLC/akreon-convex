# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Profile fresh canonical solves without publishing diagnostic timings."""

import argparse
import json
import os
import re
import subprocess
from statistics import median

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

from run import ROOT, RUST, SIZES, build, prepare_stack
from problems import canonical, validate

OUT = ROOT / "out/attribution"
TOL = 1e-7


def model(case):
    """Append equalities with unrestricted multipliers after SOC reordering."""
    problem, result = canonical(case)
    if "E" in case:
        problem["cones"] = [*problem["cones"], ["zero", len(case["d"])]]
        problem["A"] += case["E"]
        problem["b"] += case["d"]
        result["y"] += case["nu"]
    return problem, result


def timers(lines):
    """Clarabel 0.11.1 prints nested Rust Duration values in arbitrary order."""
    scale = {"ns": 1, "µs": 1000, "ms": 1e6, "s": 1e9}
    raw = {}
    for line in lines:
        match = re.fullmatch(r"\s*(.+?) : ([\d.]+)(ns|µs|ms|s)", line)
        if not match:
            raise ValueError(line)
        key, value, unit = match.groups()
        raw[key] = float(value) * scale[unit]
    phases = {
        k: raw[k]
        for k in (
            "setup",
            "default start",
            "scale cones",
            "kkt update",
            "kkt solve",
            "post-process",
        )
    }
    phases["other iteration"] = raw["IP iteration"] - sum(
        phases[k] for k in ("scale cones", "kkt update", "kkt solve")
    )
    if phases["other iteration"] < 0:
        raise ValueError(raw)
    return phases


def cases(mode, n, seed):
    lines = subprocess.check_output(
        [
            ROOT / f"out/study{mode}/benchmarks/convex_bench_{n}",
            str(seed),
            str(TOL),
            "5",
        ],
        text=True,
    )
    return [json.loads(line) for line in lines.splitlines()]


def collect(n, seed):
    order = ["ON", "OFF"] if seed % 2 else ["OFF", "ON"]
    runs = {mode: cases(mode, n, seed) for mode in order}
    for case, probe in zip(runs["OFF"], runs["ON"], strict=True):
        problem, a = model(case)
        other, p = model(probe)
        if problem != other or any(
            a[k] != p[k] for k in ("x", "y", "iterations", "status")
        ):
            raise ValueError(f"Profiling altered solution: {case['name']} {n} {seed}")
        lines = subprocess.check_output(
            [RUST / "release/convex-reference"],
            input=json.dumps(
                dict(problem, tol=TOL, samples=5, diagnose=True)
            ),
            text=True,
        ).splitlines()
        b = json.loads(lines[-1])
        row = dict(name=case["name"], size=n, seed=seed, akreon=a, clarabel=b)
        for side in (a, b):
            validate(case, problem, side, n, 1e-6)
        row["passed"] = a["passed"] and b["passed"]
        if row["passed"]:
            a.update(
                phases=p["phases"], trace=p["trace"], instrumented=median(p["times"])
            )
            b.update(phases=timers(lines[:-2]), trace=json.loads(lines[-2]))
            for side in (a, b):
                if side["trace"][-1][0] != side["iterations"]:
                    raise ValueError("Incomplete trace")
                side["ns"] = median(side.pop("times"))
                side["iteration_ns"] = (
                    sum(
                        v
                        for k, v in side["phases"].items()
                        if k not in ("setup", "post", "post-process", "default start")
                    )
                    / side["iterations"]
                )
        for side in (a, b):
            for key in ("x", "y"):
                side.pop(key)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    args = parser.parse_args()
    if args.trials < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("Use positive trials and distinct sizes")
    prepare_stack()
    for mode in ("ON", "OFF"):
        build(
            args.sizes,
            ROOT / f"out/study{mode}",
            ["-DCONVEX_PROFILE_CASES=ON", f"-DCONVEX_PROFILE_PHASES={mode}"],
        )
    OUT.mkdir(exist_ok=True)
    rows = []
    for n in args.sizes:
        for seed in range(73, 73 + args.trials):
            rows.extend(collect(n, seed))
        print(n, len(rows), sum(r["passed"] for r in rows), flush=True)
    (OUT / "study.json").write_text(json.dumps(rows, allow_nan=False))
    render(rows)


def render(rows):
    page = (
        (ROOT / "benchmarks/study.html")
        .read_text()
        .replace("__ROWS__", json.dumps(rows, allow_nan=False))
    )
    (OUT / "index.html").write_text(page)


if __name__ == "__main__":
    main()
