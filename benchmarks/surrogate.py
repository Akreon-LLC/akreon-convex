# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Seeded high-level DCP surrogate workflows for the common dashboard."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

import clarabel
import cvxpy as cp
import numpy as np
from scipy import sparse

import run

REGIMES = ("stationary", "smooth", "jump", "switch")
CASES = ("box", "allocation", "cbf", "mpc", "mhe")
DISPLAY = {
    "box": "Box LP surrogate",
    "allocation": "Allocation surrogate",
    "cbf": "CBF surrogate",
    "mpc": "MPC surrogate",
    "mhe": "MHE surrogate",
}
TOL = 1e-7
TARGET = 1e-6


def matrices(name, n):
    """Return self-contained surrogate objective and box matrices."""
    i = np.arange(n)
    eye = np.eye(n)
    if name == "box":
        P = np.zeros((n, n))
    elif name in ("allocation", "cbf"):
        P = np.diag(1 + i / n)
    elif name == "mpc":
        G = np.tril(0.25 * 0.88 ** (i[:, None] - i))
        P = G.T @ G + 0.12 * eye
    elif name == "mhe":
        D = eye[1:] - 0.93 * eye[:-1]
        P = eye + 2 * D.T @ D + np.outer(eye[0], eye[0])
    else:
        raise ValueError(name)
    return (P + P.T) / 2, np.vstack((eye, -eye))


def make_spec(name, n, count, seed):
    """Generate reproducible surrogate coefficients without timing them."""
    if name not in CASES:
        raise ValueError(name)
    if count < 4 or count % 4:
        raise ValueError("Use a positive multiple of four ticks")
    P, A = matrices(name, n)
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0, 2 * np.pi))
    base_q = rng.normal(0, 0.2, n)
    i = np.arange(n)
    ticks = []
    for k in range(count):
        regime = REGIMES[4 * k // count]
        t = 0 if regime == "stationary" else k
        offset = 0
        if regime == "jump":
            offset = 1.1 * (-1) ** (k // 25)
        elif regime == "switch":
            offset = 1.8 * (-1) ** k
        signal = np.sin(0.046 * t + phase + 0.71 * i) + offset
        if name == "box":
            q = base_q + 0.25 * signal
            b = np.r_[np.ones(n), np.zeros(n)]
            row = np.array([])
        else:
            q = -np.diag(P) * signal + base_q
            limits = np.clip(0.8 + 0.12 * np.cos(0.035 * t + i + phase), 0.2, 2)
            b = np.r_[limits, limits]
            row = np.array([])
            if name == "cbf":
                row = (0.8 + 0.19 * np.cos(0.04 * t + i + phase)) / n
                margin = 0.5 + 0.1 * np.sin(0.08 * t + phase)
                b = np.r_[b, margin]
        ticks.append((q, b, row))
    return dict(name=name, n=n, P=P, A=A, ticks=ticks)


def payload(spec):
    """Serialize fixed matrices and per-tick coefficients for the C++ driver."""
    name = spec["name"]
    n = spec["n"]
    m = spec["A"].shape[0] + int(name == "cbf")
    fields = [str(n), str(m), str(len(spec["ticks"]))]
    fields.extend(str(float(v)) for v in spec["P"].ravel())
    fields.extend(str(float(v)) for v in spec["A"].ravel())
    for q, b, row in spec["ticks"]:
        fields.extend(str(float(v)) for v in q)
        fields.extend(str(float(v)) for v in b)
        if name == "cbf":
            fields.extend(str(float(v)) for v in row)
    return " ".join(fields)


def constraints(spec, k):
    """Return the original inequality matrix for one tick."""
    A = spec["A"]
    if spec["name"] == "cbf":
        return np.vstack((A, spec["ticks"][k][2]))
    return A


def reference_tick(spec, k, tol=TOL):
    """Build and solve one fresh high-level CVXPY DCP model, timed end to end."""
    name = spec["name"]
    n = spec["n"]
    P = spec["P"]
    q, b, _ = spec["ticks"][k]
    A = constraints(spec, k)
    start = perf_counter_ns()
    try:
        x = cp.Variable(n)
        objective = q @ x if name == "box" else 0.5 * cp.quad_form(x, P) + q @ x
        inequality = A @ x <= b
        problem = cp.Problem(cp.Minimize(objective), [inequality])
        problem.solve(
            solver="CLARABEL",
            warm_start=False,
            max_threads=1,
            direct_solve_method="qdldl",
            max_iter=100,
            tol_gap_abs=tol,
            tol_gap_rel=tol,
            tol_feas=tol,
        )
        value = x.value
        elapsed = perf_counter_ns() - start
        dual = inequality.dual_value
        status = "Solved" if problem.status == cp.OPTIMAL else str(problem.status)
        iterations = int(problem.solver_stats.num_iters)
        return dict(
            status=status,
            iterations=iterations,
            times=[float(elapsed)],
            batch=1,
            x=None if value is None else value.tolist(),
            y=None if dual is None else np.asarray(dual, dtype=float).tolist(),
        )
    except cp.error.SolverError as exc:
        return dict(
            status=str(exc),
            iterations=0,
            times=[float(perf_counter_ns() - start)],
            batch=1,
            x=None,
            y=None,
        )


def kkt_metrics(P, A, b, q, x, y):
    """Scale each original-space inequality QP residual by its largest term."""
    def norm(v):
        return float(np.linalg.norm(v, ord=np.inf))

    with np.errstate(over="ignore", invalid="ignore"):
        ax = A @ x
        px = P @ x
        aty = A.T @ y
        quadratic = 0.5 * (x @ px)
        primal_cost = quadratic + q @ x
        dual_cost = -quadratic - b @ y
        metrics = dict(
            primal=norm(np.maximum(ax - b, 0)) / max(1, norm(ax), norm(b)),
            dual=norm(np.maximum(-y, 0)) / max(1, norm(y)),
            stationarity=norm(px + q + aty) / max(1, norm(px), norm(q), norm(aty)),
            gap=float(abs(primal_cost - dual_cost) / max(1, abs(primal_cost), abs(dual_cost))),
        )
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError("Nonfinite KKT residual")
    return metrics


def oracle_x(spec, k, tol=TOL, target=TARGET):
    """Solve the original conic problem independently and check its KKT system."""
    name = spec["name"]
    P = spec["P"]
    q, b, _ = spec["ticks"][k]
    A = constraints(spec, k)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.presolve_enable = False
    settings.max_iter = 100
    settings.max_threads = 1
    settings.direct_solve_method = "qdldl"
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    solver = clarabel.DefaultSolver(
        sparse.csc_matrix(np.triu(P)),
        q,
        sparse.csc_matrix(A),
        b,
        [clarabel.NonnegativeConeT(len(b))],
        settings,
    )
    solver.solve()
    solution = solver.get_solution()
    if solution.status != clarabel.SolverStatus.Solved:
        raise ValueError(f"Surrogate oracle failed for {name} tick {k}: {solution.status}")
    x = np.asarray(solution.x, dtype=float)
    y = np.asarray(solution.z, dtype=float)
    error = max(kkt_metrics(P, A, b, q, x, y).values())
    if not np.isfinite(error) or error > target:
        raise ValueError(f"Invalid surrogate oracle for {name} tick {k}")
    return x


def objective_value(name, P, q, x):
    """Evaluate the original objective in decision coordinates."""
    if name == "box":
        return float(q @ x)
    return float(0.5 * x @ P @ x + q @ x)


def attach_validation(
    side,
    spec,
    k,
    oracle,
    target=TARGET,
    oracle_error=None,
):
    """Score finite iterates independently of status and require both for a pass."""
    for key in ("validation_error", "objective", "primal", "dual", "stationarity",
                "gap", "kkt_error", "accuracy_passed"):
        side.pop(key, None)
    side["passed"] = False
    q, b, _ = spec["ticks"][k]
    x = np.asarray(side.get("x"), dtype=float)
    y = np.asarray(side.get("y"), dtype=float)
    error = None
    for key, vector, shape, label in (
        ("x", x, q.shape, "primal"),
        ("y", y, b.shape, "dual"),
    ):
        if side.get(key) is None:
            error = f"Missing {label} vector"
        elif not np.isfinite(vector).all():
            side[key] = None
            error = f"Nonfinite {label} vector"
        elif vector.shape != shape:
            error = f"Invalid {label} shape"
    if oracle_error is not None or error:
        side["validation_error"] = str(oracle_error if oracle_error is not None else error)
        return

    P = spec["P"]
    try:
        metrics = kkt_metrics(P, constraints(spec, k), b, q, x, y)
    except ValueError as exc:
        side["validation_error"] = str(exc)
        return
    value = objective_value(spec["name"], P, q, x)
    reference = objective_value(spec["name"], P, q, oracle)
    objective = abs(value - reference) / max(1, abs(reference))
    if not np.isfinite(objective):
        side["validation_error"] = "Nonfinite objective error"
        return
    kkt = max(metrics.values())
    accurate = bool(max(objective, kkt) <= target)
    side.update(
        **metrics,
        objective=float(objective),
        kkt_error=kkt,
        accuracy_passed=accurate,
        passed=side["status"] == "Solved" and accurate,
    )


def collect(name, n, count, seed, directory=run.BUILD, target=TARGET):
    """Collect paired per-tick rows for one seeded surrogate workload."""
    spec = make_spec(name, n, count, seed)
    tol = target / 10
    executable = directory / f"benchmarks/surrogate_{n}"
    output = subprocess.check_output(
        [executable, name, str(tol)], input=payload(spec), text=True
    )
    native = np.loadtxt(output.splitlines(), ndmin=2)
    if native.shape[0] != count:
        raise ValueError(f"Incomplete Akreon surrogate output for {name} N={n}")
    m = spec["A"].shape[0] + int(name == "cbf")
    references = [reference_tick(spec, k, tol) for k in range(count)]
    # Keep the independent oracle outside every timed workflow. An invalid
    # oracle invalidates the pair, but must not discard the other tick rows.
    oracles = []
    oracle_errors = []
    for k in range(count):
        try:
            oracles.append(oracle_x(spec, k, tol, target))
            oracle_errors.append(None)
        except ValueError as exc:
            oracles.append(None)
            oracle_errors.append(str(exc))
    rows = []
    for k in range(count):
        values = native[k]
        akreon = dict(
            status="Solved" if int(values[2]) else "Failed",
            iterations=int(values[1]),
            times=[float(values[0])],
            batch=1,
            x=values[3 : 3 + n].tolist(),
            y=values[3 + n : 3 + n + m].tolist(),
        )
        reference = references[k]
        oracle_error = oracle_errors[k]
        for side in (akreon, reference):
            attach_validation(side, spec, k, oracles[k], target, oracle_error)
        rows.append(
            dict(
                name=DISPLAY[name],
                size=n,
                seed=seed,
                family="End-to-end",
                mode="parametric",
                solver="CVXPY + Clarabel",
                tick=k,
                regime=REGIMES[4 * k // count],
                akreon=akreon,
                reference=reference,
            )
        )
    return rows


def collect_all(n, count, seed, directory=run.BUILD, target=TARGET):
    """Collect every surrogate workload at one size and seed."""
    for name in CASES:
        yield from collect(name, n, count, seed, directory, target)


def verify_smoke(rows, sizes, ticks, seeds, strict_sizes=(2, 4), cases=CASES):
    """Check complete smoke coverage and small-size numerical success."""
    sizes = tuple(sizes)
    seeds = tuple(seeds)
    cases = tuple(cases)
    parametric = [row for row in rows if row.get("mode") == "parametric"]
    expected = {
        (DISPLAY[name], size, seed, tick)
        for name in cases
        for size in sizes
        for seed in seeds
        for tick in range(ticks)
    }
    actual = [
        (row["name"], row["size"], row["seed"], row["tick"])
        for row in parametric
    ]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete surrogate smoke coverage")
    for row in parametric:
        if row["size"] not in strict_sizes:
            continue
        if not (row["akreon"]["passed"] and row["reference"]["passed"]):
            raise ValueError(f"Unusable surrogate result: {row}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=run.SIZES, default=run.SIZES)
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--target", type=float, choices=[1e-6, 1e-9], default=TARGET)
    parser.add_argument("--build-dir", type=Path, default=run.BUILD)
    parser.add_argument("--output", type=Path, default=run.ROOT / "out/surrogate.json")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--verify-smoke", action="store_true")
    args = parser.parse_args()
    if args.ticks < 8 or args.ticks % 4:
        parser.error("Use at least eight ticks in multiples of four")
    if args.trials < 1:
        parser.error("Use a positive trial count")
    run.prepare_stack()
    if not args.skip_build:
        run.build(
            args.sizes,
            args.build_dir,
            ["-DCONVEX_PARAMETRIC=ON", "-DCONVEX_TRAJECTORY=OFF"],
            ["convex_heap", *run.surrogate_targets(args.sizes)],
        )
    rows = []
    for n in args.sizes:
        for i in range(args.trials):
            rows.extend(
                collect_all(
                    n, args.ticks, args.seed + i, args.build_dir, args.target
                )
            )
    if args.verify_smoke:
        verify_smoke(
            rows,
            sizes=args.sizes,
            ticks=args.ticks,
            seeds=[args.seed + i for i in range(args.trials)],
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, allow_nan=False))
    print(args.output)


if __name__ == "__main__":
    main()
