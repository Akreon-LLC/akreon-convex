# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Original-space diagnostics for seeded surrogate iterates, including failed solves."""

from collections import defaultdict

import numpy as np

import surrogate

METRICS = ("primal", "dual", "stationarity", "gap", "mean", "worst")
THRESHOLDS = [10.0**-i for i in range(3, 11)]


def residuals(spec, tick, side):
    """Return six residuals or mark an unavailable primal-dual pair."""
    q, b, _ = spec["ticks"][tick]
    try:
        x = np.asarray(side.get("x"), dtype=float)
        y = np.asarray(side.get("y"), dtype=float)
        if x.shape != q.shape or y.shape != b.shape:
            return None
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return None
        A = surrogate.constraints(spec, tick)
        metrics = surrogate.kkt_metrics(spec["P"], A, b, q, x, y)
        with np.errstate(over="raise", invalid="raise"):
            products = np.abs((b - A @ x) * y)
            metrics.update(mean=products.mean(), worst=products.max())
    except (ValueError, TypeError, OverflowError, FloatingPointError):
        return None
    return [metrics[key] for key in METRICS]


def summarize(values):
    """Pool individual measured ticks before calculating quantiles."""
    valid = values[np.isfinite(values[:, 0])]
    result = dict(total=len(values), valid=len(valid), solved=int(values[:, -2].sum()),
                  median_us=float(np.median(values[:, -1])), metrics={})
    for key, column in zip((*METRICS, "objective"), values.T):
        finite = column[np.isfinite(column)]
        if len(finite):
            result["metrics"][key] = dict(
                count=len(finite),
                quantiles=np.percentile(finite, [50, 95, 99, 100]).tolist(),
                counts=[int(np.count_nonzero(finite <= t)) for t in THRESHOLDS],
            )
    return result


def profiles(rows, ticks):
    """Replay each stream once and retain only small aggregates for the dashboard."""
    names = {label: key for key, label in surrogate.DISPLAY.items()}
    streams = defaultdict(list)
    for row in rows:
        if row.get("mode") == "parametric" and row["tick"] > 0:
            streams[row["name"], row["size"], row["seed"]].append(row)
    groups = defaultdict(list)
    for (name, n, seed), stream in streams.items():
        spec = surrogate.make_spec(names[name], n, ticks, seed)
        values = np.full((len(stream), 2, len(METRICS) + 3), np.nan)
        for i, row in enumerate(stream):
            for j, key in enumerate(("akreon", "reference")):
                side = row[key]
                errors = residuals(spec, row["tick"], side)
                if errors is not None:
                    values[i, j, :-3] = errors
                values[i, j, -3] = side.get("objective", np.nan)
                values[i, j, -2] = side["status"] == "Solved"
                values[i, j, -1] = side["times"][0] / 1000
        for group in ((name, n), (name, None), (None, n), (None, None)):
            groups[group].append(values)
    cells = []
    for (name, n), blocks in groups.items():
        combined = np.concatenate(blocks)
        cells.append(dict(name=name, n=n, sides=[summarize(v) for v in combined.transpose(1, 0, 2)]))
    return dict(thresholds=THRESHOLDS, cells=cells)
