# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Convert emitted models and check optimality independently of solver status."""

import numpy as np

CAPABILITIES = {"Clarabel": {"soc", "psd", "nonnegative"}}
QP = {"Box QP", "Dense QP", "Factored QP"}
OBJECTIVE_UPDATE_CASES = {"Box LP"} | QP


def check_qp_factors(dense, factored):
    """Reject mismatched objectives before comparing representations."""
    d = np.asarray(factored["factor_diagonal"])
    u = np.asarray(factored["direction"])
    if (
        dense["linear"] != factored["linear"]
        or dense["hessian"] != factored["hessian"]
        or not np.allclose(
            np.diag(d * d) + np.outer(u, u), dense["hessian"], atol=0, rtol=1e-14
        )
    ):
        raise ValueError("Dense and factored QP objectives differ")


def blocks(cones):
    """Yield the packed row interval of each cone."""
    start = 0
    for kind, size in cones:
        width = size * (size + 1) // 2 if kind == "psd" else size
        yield kind, size, slice(start, start + width)
        start += width


def canonical(case):
    """Convert scalar-last SOC rows and their multipliers to scalar-first."""
    result = case["result"]
    order = np.arange(len(case["b"]))
    for kind, _, rows in blocks(case["cones"]):
        if kind == "soc":
            order[rows] = np.roll(order[rows], 1)
    problem = dict(q=case["q"], cones=case["cones"])
    problem["P"] = np.zeros((len(case["q"]),) * 2).tolist()
    for key in ("A", "b"):
        problem[key] = np.asarray(case[key])[order].tolist()
    return problem, dict(result, y=np.asarray(result["y"])[order].tolist())


def native(case):
    """Recover the original box QP without epigraph variables or cone lifts."""
    q = case["linear"]
    n = len(q)
    P = np.diag(case["diagonal"]) if "diagonal" in case else np.array(case["hessian"])
    return dict(
        P=np.triu(P).tolist(),
        q=q,
        A=np.vstack([np.eye(n), -np.eye(n)]).tolist(),
        b=[1] * n + [0] * n,
        cones=[["nonnegative", 2 * n]],
    )


def violation(v, cones):
    """Maximum primal or dual violation for the supported self-dual blocks."""
    worst = 0.0
    for kind, size, rows in blocks(cones):
        part = v[rows]
        if kind == "free":
            continue
        if kind == "zero":
            error = np.max(np.abs(part))
        elif kind == "nonnegative":
            error = -min(part)
        elif kind == "soc":
            error = np.linalg.norm(part[1:]) - part[0]
        elif kind == "psd":
            matrix = np.zeros((size, size))
            matrix[np.tril_indices(size)] = part / np.sqrt(2.0)
            matrix[np.diag_indices(size)] *= np.sqrt(2.0)
            error = -np.linalg.eigvalsh(matrix)[0]
        else:
            raise ValueError(kind)
        worst = max(worst, error)
    return worst


def _bounded_qp_optimum(P, q):
    """Solve a box-constrained QP when the unconstrained oracle is outside the box."""
    import cvxpy as cp

    x = cp.Variable(len(q))
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.quad_form(x, P) + q @ x), [x >= 0, x <= 1]
    )
    problem.solve(
        solver="CLARABEL",
        warm_start=False,
        max_threads=1,
        direct_solve_method="qdldl",
        max_iter=100,
        tol_gap_abs=1e-10,
        tol_gap_rel=1e-10,
        tol_feas=1e-10,
    )
    if problem.status != cp.OPTIMAL or x.value is None:
        raise ValueError("Bounded QP oracle failed")
    return float(problem.value)


def original(case, x, n):
    """Return objective error and feasibility in the original decision space."""
    name = case["name"]
    q = np.asarray(case["q"])
    if name == "PSD bounds SDP":
        optimum = np.minimum(q, 0).sum()
        value = q @ x
        identity = np.eye(n)[np.tril_indices(n)]
        infeasible = violation(np.r_[x, identity - x], case["cones"])
    else:
        x, q = x[:n], q[:n]
        value = q @ x
        if name in ("Ball SOCP", "Quadratic bound QCQP"):
            optimum = -np.linalg.norm(q)
            infeasible = max(0.0, np.linalg.norm(x) - 1)
        else:
            infeasible = max(0.0, max(x) - 1, -min(x))
            if name in ("Box LP", "Paired LP"):
                optimum = np.minimum(q, 0).sum()
            elif name in QP or name == "Paired QP":
                q = np.array(case["linear"])
                P = (
                    np.diag(case["diagonal"])
                    if "diagonal" in case
                    else np.array(case["hessian"])
                )
                exact = (
                    np.clip(-q / case["diagonal"], 0, 1)
                    if "diagonal" in case
                    else np.linalg.solve(P, -q)
                )
                if name == "Paired QP":
                    # Substitute x[j] = 1 - x[i] on each paired face.
                    for i in range(0, 2 * len(case["d"]), 2):
                        j = i + 1
                        exact[i] = np.clip(
                            (P[j, j] + q[j] - q[i]) / (P[i, i] + P[j, j]), 0, 1
                        )
                        exact[j] = 1 - exact[i]
                if name in ("Dense QP", "Factored QP") and np.any(
                    (exact < 0) | (exact > 1)
                ):
                    optimum = _bounded_qp_optimum(P, q)
                else:
                    optimum = 0.5 * exact @ P @ exact + q @ exact
                value = 0.5 * x @ P @ x + q @ x
            else:
                raise ValueError(name)
    return abs(value - optimum) / (1 + abs(optimum)), infeasible


def validate(case, problem, result, n, target):
    """Record strict validation separately from solver performance."""
    result["passed"] = False
    if result["status"] == "Unsupported":
        return
    x, y = (np.array(result.get(k), dtype=float) for k in ("x", "y"))
    if x.shape != (len(problem["q"]),) or y.shape != (len(problem["b"]),):
        result["validation_error"] = "Missing or invalid vector"
        return
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        result["validation_error"] = "Nonfinite"
        return
    A, b, q, U = (np.array(problem[k]) for k in ("A", "b", "q", "P"))
    P = U + np.triu(U, 1).T
    slack = b - A @ x
    norm = np.linalg.norm
    error, feasibility = original(case, x, n)
    metrics = dict(
        objective=error,
        primal=max(feasibility, violation(slack, problem["cones"]) / (1 + norm(b))),
        dual=max(
            violation(
                y, [(k if k != "zero" else "free", m) for k, m in problem["cones"]]
            )
            / (1 + norm(y)),
            norm(P @ x + q + A.T @ y) / (1 + norm(q)),
        ),
        gap=abs(x @ P @ x + q @ x + b @ y)
        / (1 + abs(0.5 * x @ P @ x + q @ x) + abs(0.5 * x @ P @ x + b @ y)),
    )
    if not np.isfinite(list(metrics.values())).all():
        result["validation_error"] = "Nonfinite"
        return
    result.update(metrics)
    result["passed"] = result["status"] == "Solved" and bool(max(metrics.values()) <= target)
