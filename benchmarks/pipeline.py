# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Compare fixed and objective-update End-to-end modeling workflows."""

from time import perf_counter_ns

import cvxpy as cp
import numpy as np

from problems import OBJECTIVE_UPDATE_CASES, QP, original


def check(case, result, n, target):
    """Compare both modelers in original coordinates regardless of their lifts."""
    result["passed"] = False
    x = np.asarray(result.get("x"), dtype=float)
    size = n * (n + 1) // 2 if case["name"] == "PSD bounds SDP" else n
    if x.shape != (size,) or not np.isfinite(x).all():
        result["validation_error"] = "Missing or invalid primal vector"
        return
    objective, primal = original(case, x, n)
    if not np.isfinite([objective, primal]).all():
        result["validation_error"] = "Nonfinite"
        return
    result.update(
        objective=float(objective),
        primal=float(primal),
        passed=result["status"] == "Solved" and bool(max(objective, primal) <= target),
    )


def _objective_update_model(case, n):
    """Build a cached DCP/DPP model with only the original linear cost varying."""
    name = case["name"]
    if name not in OBJECTIVE_UPDATE_CASES:
        raise ValueError(f"Objective updates are not supported for {name}")
    q = np.asarray(case.get("linear", case["q"]), dtype=float)[:n]
    cost = cp.Parameter(n)
    variable = cp.Variable(n)
    objective = cost @ variable
    if name == "Factored QP":
        diagonal = np.asarray(case["factor_diagonal"], dtype=float)
        direction = np.asarray(case["direction"], dtype=float)
        objective += 0.5 * (
            cp.sum_squares(cp.multiply(diagonal, variable))
            + cp.square(direction @ variable)
        )
    elif name in QP:
        P = (
            np.diag(case["diagonal"])
            if "diagonal" in case
            else np.asarray(case["hessian"], dtype=float)
        )
        objective += 0.5 * cp.quad_form(variable, P)
    constraints = [variable >= 0, variable <= 1]
    cached = cp.Problem(cp.Minimize(objective), constraints)
    if not cached.is_dcp() or not cached.is_dpp():
        raise ValueError(f"Objective-update model is not DCP/DPP for {name}")
    return cached, variable, cost, q


def reference(case, n, tol, samples, update):
    """Time fixed fresh models or an objective-only End-to-end subset.

    The update path keeps constraints and quadratic coefficients fixed and
    caches a CVXPY parameterized graph. It is not a full varying trajectory.
    """
    name = case["name"]
    q = np.asarray(case.get("linear", case["q"]), dtype=float)
    if name == "Factored QP":
        factor_diagonal = np.asarray(case["factor_diagonal"], dtype=float)
        direction = np.asarray(case["direction"], dtype=float)
    elif name in QP:
        P = (
            np.diag(case["diagonal"])
            if "diagonal" in case
            else np.asarray(case["hessian"])
        )
    elif name == "PSD bounds SDP":
        rows, cols = np.tril_indices(n)
        diagonal = q[rows == cols]
    else:
        q = q[:n]
    if update:
        cached, variable, cost, q = _objective_update_model(case, n)

    def model(runtime_cost):
        if update:
            cost.value = runtime_cost
            return cached, variable
        if name == "PSD bounds SDP":
            X = cp.Variable((n, n), symmetric=True)
            return (
                cp.Problem(
                    cp.Minimize(diagonal @ cp.diag(X)), [X >> 0, X << np.eye(n)]
                ),
                X,
            )
        x = cp.Variable(n)
        objective = q @ x
        if name == "Factored QP":
            objective += 0.5 * (
                cp.sum_squares(cp.multiply(factor_diagonal, x))
                + cp.square(direction @ x)
            )
        elif name in QP:
            objective += 0.5 * cp.quad_form(x, P)
        if name == "Ball SOCP":
            constraints = [cp.norm(x, 2) <= 1]
        elif name == "Quadratic bound QCQP":
            constraints = [cp.sum_squares(x) <= 1]
        elif name in QP or name == "Box LP":
            constraints = [x >= 0, x <= 1]
        else:
            raise ValueError(name)
        return cp.Problem(cp.Minimize(objective), constraints), x

    def solve(runtime_cost=q):
        problem, x = model(runtime_cost)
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
        if value is not None and name == "PSD bounds SDP":
            value = value[rows, cols]
            value[rows != cols] *= np.sqrt(2.0)
        return problem, value

    try:
        if update:
            solve(-q)
        probe, value = solve()
        linear = probe._solver_cache["CLARABEL"].get_info().linsolver
        if (linear.name, linear.threads) != ("qdldl", 1):
            raise RuntimeError(f"Unexpected Clarabel backend {linear}")
        result = dict(
            status="Solved" if probe.status == cp.OPTIMAL else probe.status,
            iterations=probe.solver_stats.num_iters,
            threads=linear.threads,
            backend=linear.name,
            times=[],
            batch=1,
        )
        if value is not None and np.isfinite(value).all():
            result["x"] = value.tolist()
        if result["status"] != "Solved":
            return result

        def elapsed():
            if update:
                solve(-q)  # Prime the graph with a different optimum outside timing.
            start = perf_counter_ns()
            for _ in range(result["batch"]):
                solve()
            return perf_counter_ns() - start

        while result["batch"] < 2**20 and elapsed() < 50000:
            result["batch"] *= 2
        result["times"] = [elapsed() / result["batch"] for _ in range(samples)]
        return result
    except cp.error.SolverError as exc:
        return dict(status=str(exc), times=[])
