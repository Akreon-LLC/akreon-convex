# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Aggregate paired successes and render an offline heatmap from a saved run."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


END_TO_END = "End-to-end"
FIXED = "fixed"
COST_UPDATE = "cost_update"


def _failure_reason(side):
    """Separate native status from unavailable validation data."""
    error = side.get("validation_error")
    if side["status"] != "Solved":
        return f'{side["status"]} ({error})' if error else side["status"]
    return f"quality unavailable ({error})" if error else None


def _accurate(side, checks, target):
    """Missing measurements cannot establish accuracy, even for a native solve."""
    if side.get("validation_error"):
        return False
    for label in checks:
        value = side.get(label)
        if value is None or not math.isfinite(value) or not 0 <= value <= target:
            return False
    return True


def _measurements(rows, target, stream=False):
    """Time jointly accurate pairs independently of native termination."""
    measured = [r for r in rows if not stream or r["tick"] > 0]
    keys = ("akreon", "reference")
    checks = ["objective", "primal"]
    if stream or rows[0]["family"] == "Canonical":
        checks.extend(["dual", "gap"])
    if stream:
        checks.append("stationarity")
    accurate = {
        key: [_accurate(row[key], checks, target) for row in measured] for key in keys
    }
    joint = [
        row
        for row, a, b in zip(measured, accurate["akreon"], accurate["reference"])
        if a and b
    ]
    # A usable iterate can come from an untimed CVXPY probe.
    paired = [
        row for row in joint
        if all(
            row[k].get("times")
            and all(math.isfinite(t) and t > 0 for t in row[k]["times"])
            for k in keys
        )
    ]
    counts = {}
    metrics = {}
    failures = []
    for row in rows:
        for key, label in zip(keys, ("Akreon", row["solver"])):
            side = row[key]
            where = f'{label} seed {row["seed"]}'
            if stream:
                where += f' tick {row["tick"]}'
            if reason := _failure_reason(side):
                failures.append(f"{where}: {reason}")

    for key in keys:
        sides = [r[key] for r in measured]
        solved = sum(s["status"] == "Solved" for s in sides)
        passed = sum(
            s["status"] == "Solved" and ok
            for s, ok in zip(sides, accurate[key])
        )
        counts[key] = dict(
            Solved=solved,
            Accurate=sum(accurate[key]),
            Passed=passed,
            accurate_without_solve=sum(
                ok and side["status"] != "Solved"
                for ok, side in zip(accurate[key], sides)
            ),
        )
        for label in ("Solved", "Accurate", "Passed"):
            metrics.setdefault(label, []).append(100 * counts[key][label] / len(sides))
        for label in ("objective", "primal", "dual", "stationarity", "gap"):
            values = [s[label] for s in sides if s.get(label) is not None]
            metrics.setdefault(label, []).append(max(values, default=None))
        if not paired:
            continue
        timed = [r[key] for r in paired]
        latency = [s["times"][0] / 1000 for s in timed]
        for label, value in (
            ("Median", median(latency)),
            ("P95", np.percentile(latency, 95)),
        ):
            metrics.setdefault(label, []).append(value)
        if all(r[k].get("iterations") is not None for r in paired for k in keys):
            metrics.setdefault("Iterations", []).append(median(s["iterations"] for s in timed))
        for label in ("allocations", "bytes"):
            if all(label in r[k] for r in paired for k in keys):
                metrics.setdefault(label, []).append(median(s[label] for s in timed))
        if not stream and paired[0] is measured[0]:
            for percentile in (50, 99):
                metrics.setdefault(f"Fixed P{percentile}", []).append(
                    np.percentile(timed[0]["times"], percentile) / 1000
                )
    if paired:
        metrics["Speedup"] = [
            median(r["reference"]["times"][0] / r["akreon"]["times"][0] for r in paired)
        ]
    return dict(
        metrics={k: v for k, v in metrics.items() if v != [None, None]},
        paired=len(paired),
        jointly_accurate=len(joint),
        counts=counts,
        total=len(measured),
        failures=failures,
    )


def _normalize(row):
    """Normalize legacy family labels to the End-to-end subset schema."""
    row = dict(row)
    if row["family"] == "Cost update":
        row["family"] = END_TO_END
        row["mode"] = COST_UPDATE
    elif row["family"] == END_TO_END:
        row.setdefault("mode", FIXED)
    return row


def _summarize_fixed(rows, target):
    """Aggregate fixed rows without merging their paired seeds."""
    groups = defaultdict(dict)
    for row in rows:
        key = (
            row["family"],
            row.get("mode"),
            row["solver"],
            row["name"],
            row["size"],
        )
        if row["seed"] in groups[key]:
            raise ValueError("Duplicate paired seed")
        groups[key][row["seed"]] = row
    cells = []
    for (family, mode, solver, name, n), seeds in groups.items():
        rows = list(seeds.values())
        if any(r["reference"]["status"] == "Unsupported" for r in rows):
            cells.append(
                dict(
                    family=family,
                    mode=mode,
                    solver=solver,
                    name=name,
                    n=n,
                    unsupported=True,
                )
            )
            continue
        cells.append(
            dict(
                family=family,
                mode=mode,
                solver=solver,
                name=name,
                n=n,
                **_measurements(rows, target),
            )
        )
    return cells


def _stream_identity(row):
    return (
        row["family"],
        row["mode"],
        row["solver"],
        row["name"],
        row["size"],
    )


def _stream_cell(rows, regime, target):
    first = rows[0]
    family = first["family"]
    mode = first["mode"]
    solver = first["solver"]
    name = first["name"]
    n = first["size"]
    if any(r["reference"]["status"] == "Unsupported" for r in rows):
        return dict(
            family=family,
            mode=mode,
            regime=regime,
            solver=solver,
            name=name,
            n=n,
            unsupported=True,
        )
    return dict(
        family=family,
        mode=mode,
        regime=regime,
        solver=solver,
        name=name,
        n=n,
        **_measurements(rows, target, stream=True),
    )


def _summarize_stream(rows, target):
    """Aggregate tick pairs by workload, size, solver, and regime."""
    identities = dict.fromkeys(_stream_identity(row) for row in rows)
    seen = defaultdict(set)
    for row in rows:
        identity = _stream_identity(row)
        pair = (row["seed"], row["tick"])
        if pair in seen[identity]:
            raise ValueError("Duplicate paired tick")
        seen[identity].add(pair)
    cells = []
    for identity in identities:
        selected = [row for row in rows if _stream_identity(row) == identity]
        regimes = ["all", *dict.fromkeys(row["regime"] for row in selected)]
        for regime in regimes:
            group = [
                row
                for row in selected
                if regime == "all" or row["regime"] == regime
            ]
            if any(row["tick"] > 0 for row in group):
                cells.append(_stream_cell(group, regime, target))
    return cells


def summarize(rows, target=1e-6):
    """Aggregate fixed and parameter-varying rows without merging their pairs."""
    rows = [_normalize(row) for row in rows]
    fixed = [row for row in rows if row.get("mode") != "parametric"]
    stream = [row for row in rows if row.get("mode") == "parametric"]
    return [*_summarize_fixed(fixed, target), *_summarize_stream(stream, target)]


def render(data, path):
    """Embed only aggregate results and provenance, keeping raw iterates separate."""
    payload = {k: v for k, v in data.items() if k != "rows"}
    if data.get("parametric_validation") != "scaled-inf-v1" and any(
        row.get("mode") == "parametric" for row in data["rows"]
    ):
        raise ValueError("Regenerate legacy parametric results with scaled-inf-v1 checks")
    # Native QP trials compare different formulations and stay in the raw run.
    payload.setdefault("target", 1e-6)
    payload["cells"] = summarize(
        (r for r in data["rows"] if r["family"] != "Native"), payload["target"]
    )
    if data.get("parametric_validation") == "scaled-inf-v1":
        from quality import profiles

        payload["quality"] = profiles(data["rows"], data["parametric_ticks"])
    write_dashboard(payload, path)


def write_dashboard(payload, path):
    """Render an already aggregated run."""
    template = Path(__file__).with_name("dashboard.html").read_text()
    path.write_text(
        template.replace(
            "{{DATA}}", json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    source = Path(sys.argv[1])
    render(json.loads(source.read_text()), source.with_name("index.html"))
