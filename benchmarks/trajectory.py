# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Repeated native solves on synthetic control and estimation streams."""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np
import run
from problems import violation

BUILD = run.ROOT / "out/trajectory"
CASES = ("allocation", "cbf", "mpc", "mhe", "robust")
REGIMES = ("stationary", "smooth", "jump", "switch")
SMOKE_SIZES = (2, 4)


def driver_sizes(sizes):
    """Include the fixed smoke drivers in targeted as well as full builds."""
    return tuple(sorted(set(sizes).union(SMOKE_SIZES)))


def stream(name, n, count):
    """Generate native P, A and a reproducible sequence of q, b, barrier row."""
    i = np.arange(n)
    eye = np.eye(n)
    A = np.vstack((eye, -eye))
    P = np.diag(1 + i / n)
    if name == "cbf":
        A = np.vstack((A, np.ones(n)))
    if name == "mpc":
        # x[k+1] = .88 x[k] + .25 u[k], unit tracking weight.
        G = np.tril(0.25 * 0.88 ** (i[:, None] - i))
        P = G.T @ G + 0.12 * eye
    if name == "mhe":
        D = eye[1:] - 0.93 * eye[:-1]
        P = eye + 2 * D.T @ D + np.outer(eye[0], eye[0])
    if name == "robust":
        H = np.vstack((eye + 0.15 * np.roll(eye, 1, axis=1), np.ones(n) / n))
        A = np.pad(np.vstack((A, np.zeros(n), H)), ((0, 0), (0, 1)))
        A[2 * n, n] = -1
        P = np.zeros((n + 1, n + 1))
    ticks = []
    for k in range(count):
        regime = REGIMES[4 * k // count]
        t = 0 if regime == "stationary" else k
        offset = 0
        if regime == "jump":
            offset = 1.1 * (-1) ** (k // 25)
        elif regime == "switch":
            offset = 1.8 * (-1) ** k
        signal = np.sin(0.046 * t + 0.71 * i) + offset
        limits = 0.8 + 0.12 * np.cos(0.035 * t + i)
        b = np.r_[limits, limits]
        row = np.array([])
        q = -P.diagonal()[:n] * signal
        if name == "cbf":
            row = (0.8 + 0.19 * np.cos(0.04 * t + i)) / n
            b = np.r_[b, 0.12 + 0.08 * np.sin(0.08 * t)]
        if name == "mpc":
            reference = np.sin(0.046 * (t + i + 1)) + offset
            q = G.T @ (0.4 * np.sin(0.046 * t) * 0.88 ** (i + 1) - reference)
        if name == "mhe":

            def observation(j):
                return np.sin(0.046 * j) + 0.08 * np.sin(1.33 * j)

            q = -observation(t + i) - offset
            q[0] -= observation(t - 1)
            b = np.ones(2 * n) * 0.85
        if name == "robust":
            q = np.r_[np.full(n, 0.1 / n), 1.0]
            b = np.r_[
                np.ones(2 * n),
                0.0,
                H @ signal,
            ]
            b[-1] += 0.15
        ticks.append((q, b, row))
    return P, A, ticks


def lift(P, A, ticks, n):
    """Akreon uses ||[sqrt(2) Lx, t-1]|| <= t+1 for t >= x'Px/2."""
    if len(P) > n:
        return A, ticks
    m = len(A)
    B = np.zeros((m + n + 2, n + 1))
    B[:m, :n] = A
    B[m, n] = -1
    B[m + 1 : -1, :n] = -np.sqrt(2) * np.linalg.cholesky(P).T
    B[-1, n] = -1
    return B, [
        (np.r_[q, 1.0], np.r_[b, 1.0, np.zeros(n), -1.0], row) for q, b, row in ticks
    ]


def inputs(name, n, count, directory):
    """Build matched conic models and separate native-QP reference models."""
    P, A, ticks = stream(name, n, count)
    m = 2 * n + int(name == "cbf")
    B, lifted = lift(P, A, ticks, n)
    order = np.r_[0:m, m + 1 : len(B), m]

    # Akreon stores the SOC scalar last; B and lifted retain Clarabel's
    # scalar-first order. Both ranked solvers receive the same lifted problem.
    values = [(-B[order]).ravel()]
    for q, b, row in lifted:
        values.extend((q, b[order], -row))
    fields = list(map(str, np.concatenate(values).tolist()))
    fields.insert(B.size, str(count))
    cpp = " ".join(fields)
    zero = np.zeros((B.shape[1], B.shape[1]))
    conic = json.dumps(
        dict(P=zero, A=B, bounds=m, ticks=lifted), default=np.ndarray.tolist
    )
    yield dict(
        solver="Clarabel",
        family="conic",
        exe=run.RUST / "release/trajectory",
        payload=conic,
        P=zero,
        A=B.copy(),
        ticks=lifted,
        m=m,
    )
    yield dict(
        solver="Akreon",
        family="conic",
        exe=directory / f"benchmarks/trajectory_{n}",
        payload=cpp,
        P=zero,
        A=B.copy(),
        ticks=lifted,
        m=m,
    )

    if name != "robust":
        # Native QP is a separate, unranked Clarabel reference family.
        native = json.dumps(
            dict(P=np.triu(P), A=A, bounds=m, ticks=ticks),
            default=np.ndarray.tolist,
        )
        yield dict(
            solver="Clarabel",
            family="native",
            exe=run.RUST / "release/trajectory",
            payload=native,
            P=P.copy(),
            A=A.copy(),
            ticks=ticks,
            m=m,
        )


def check(P, A, q, b, m, x, y):
    """Normalized primal, dual and signed-objective gap in solver coordinates."""
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return (np.inf,) * 3
    cones = [("nonnegative", m)]
    if len(b) > m:
        cones.append(("soc", len(b) - m))
    norm = np.linalg.norm
    primal = violation(b - A @ x, cones) / (1 + norm(b))
    dual = max(
        violation(y, cones) / (1 + norm(y)), norm(P @ x + q + A.T @ y) / (1 + norm(q))
    )
    quadratic = 0.5 * x @ P @ x
    p = quadratic + q @ x
    d = -quadratic - b @ y
    metrics = primal, dual, abs(p - d) / (1 + abs(p) + abs(d))
    return metrics if np.isfinite(metrics).all() else (np.inf,) * 3


def replay_matches(results, replay):
    """Timing and allocation replay must solve identical primal/dual problems."""
    return (
        results.shape == replay.shape
        and np.array_equal(results[:, 1:4], replay[:, 1:4])
        and np.array_equal(results[:, 6:], replay[:, 6:], equal_nan=True)
    )


def collect(name, n, count, directory=BUILD):
    for spec in inputs(name, n, count, directory):
        solver = spec["solver"]
        family = spec["family"]
        P, A, ticks, m = (spec[k] for k in ("P", "A", "ticks", "m"))
        modes = ["cold", "cached"]
        if solver == "Akreon":
            modes.append("warm")
            if name in ("mpc", "mhe"):
                modes.append("shift")
        for mode in modes:

            def execute(kind):
                env = run.replay_env(directory) if kind == "heap" else None
                data = subprocess.check_output(
                    [spec["exe"], name, mode, kind],
                    input=spec["payload"],
                    text=True,
                    env=env,
                )
                return np.loadtxt(data.splitlines(), ndmin=2)

            results = execute("time")
            replay = execute("heap")
            if not replay_matches(results, replay):
                raise ValueError("Allocation replay diverged")
            for k, ((q, b, row), result, heap) in enumerate(
                zip(ticks, results, replay, strict=True)
            ):
                if row.size:
                    A[m - 1, :n] = row
                x = result[6 : 6 + len(q)]
                y = result[6 + len(q) :]
                if solver == "Akreon":
                    y = np.r_[y[:m], y[-1], y[m:-1]]
                primal, dual, gap = check(P, A, q, b, m, x, y)
                yield dict(
                    case=name,
                    n=n,
                    horizon=n if name in ("mpc", "mhe") else "",
                    variables=len(q),
                    rows=len(b),
                    family=family,
                    solver=solver,
                    mode=mode,
                    tick=k,
                    regime=REGIMES[4 * k // count],
                    us=result[0] / 1000,
                    iterations=int(result[1]),
                    solved=int(result[2]),
                    warm=int(result[3] > 0),
                    retry=int(result[3] == 2),
                    allocations=int(heap[4]),
                    bytes=int(heap[5]),
                    primal=primal,
                    dual=dual,
                    gap=gap,
                    passed=int(result[2] and max(primal, dual, gap) <= 1e-6),
                    status="Solved" if result[2] else "Failed",
                )


def summarize(rows):
    def key(row):
        return row.get("family", "conic"), row["solver"], row["mode"]

    for family, solver, mode in dict.fromkeys(key(r) for r in rows):
        selected = [r for r in rows if key(r) == (family, solver, mode)]
        for regime in ("all", *REGIMES):
            group = [
                r for r in selected if r["tick"] and regime in ("all", r["regime"])
            ]
            first = group[0]
            summary = {
                k: first[k]
                for k in (
                    "case",
                    "n",
                    "horizon",
                    "variables",
                    "rows",
                    "solver",
                    "mode",
                )
            }
            summary["family"] = family
            summary.update(regime=regime, ticks=len(group))
            for key_name in ("passed", "warm", "retry"):
                summary[key_name] = sum(r[key_name] for r in group)
            for key_name in ("us", "iterations"):
                values = [r[key_name] for r in group if r[key_name] is not None]
                for label, value in zip(
                    ("median", "p95", "p99", "max"),
                    np.percentile(values, [50, 95, 99, 100])
                    if values
                    else ("", "", "", ""),
                ):
                    summary[key_name + "_" + label] = (
                        round(value, 3) if value != "" else ""
                    )
            for key_name in ("allocations", "bytes"):
                summary[key_name + "_max"] = max(r[key_name] for r in group)
            yield summary


def write(file, rows):
    writer = csv.DictWriter(file, fieldnames=rows[0])
    if not file.tell():
        writer.writeheader()
    writer.writerows(rows)
    file.flush()


def verify_smoke(groups):
    """Require complete supported smoke coverage and exercised warm policies."""
    for group in groups:
        if group["regime"] != "all":
            continue
        ticks = group.get("ticks", 1)
        warm = group["mode"] in ("warm", "shift")
        if group["passed"] != ticks or (warm and group["warm"] != ticks):
            raise ValueError(f"Unusable trajectory smoke result: {group}")


def report(output):
    """Render an offline dashboard from the per-mode summaries."""
    with (output / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(rows).replace("<", r"\u003c")
    (output / "index.html").write_text(template.replace("TRAJECTORY_DATA", data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=run.SIZES, default=run.SIZES
    )
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=run.ROOT / "out/parametric")
    parser.add_argument("--build-dir", type=Path, default=BUILD)
    parser.add_argument("--verify-smoke", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if args.ticks < 8 or args.ticks % 4:
        parser.error("Use at least eight ticks in multiples of four")
    run.prepare_stack()
    if args.skip_build:
        run.build_reference()
    else:
        run.build(
            args.sizes,
            args.build_dir,
            ["-DCONVEX_TRAJECTORY=ON", "-DCONVEX_PARAMETRIC=OFF"],
            [
                "convex_heap",
                *(f"trajectory_{n}" for n in driver_sizes(args.sizes)),
            ],
        )
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = run.provenance(args.build_dir, ("clarabel",))
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2))
    with (args.output / "ticks.csv").open("w") as raw, (
        args.output / "summary.csv"
    ).open("w") as summary:
        for n in args.sizes:
            for name in CASES:
                if name == "mhe" and n < 4:
                    continue
                print(name, n, flush=True)
                rows = list(collect(name, n, args.ticks, args.build_dir))
                write(raw, rows)
                groups = list(summarize(rows))
                write(summary, groups)
                if args.verify_smoke:
                    verify_smoke(groups)
    report(args.output)


if __name__ == "__main__":
    main()
