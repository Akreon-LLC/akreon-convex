# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Build native drivers and collect paired, seeded cold solves."""

import argparse
import json
import os
import platform
import resource
import tomllib
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

from problems import (
    CAPABILITIES,
    OBJECTIVE_UPDATE_CASES,
    QP,
    canonical,
    check_qp_factors,
    native,
    validate,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "out/bench"
RUST = ROOT / "out/rust"
SIZES = (2, 4, 6, 8, 16, 32, 64)
PARAMETRIC_SMOKE_SIZES = (2, 4)


def surrogate_targets(sizes):
    """Include the fixed smoke drivers in targeted as well as full builds."""
    driver_sizes = sorted(set(sizes).union(PARAMETRIC_SMOKE_SIZES))
    return [f"surrogate_{n}" for n in driver_sizes]


def prepare_stack():
    """Allow large fixed-size workspaces in native child processes."""
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if platform.system() != "Darwin" and soft != resource.RLIM_INFINITY:
        resource.setrlimit(
            resource.RLIMIT_STACK,
            (max(soft, min(256 << 20, hard) if hard > 0 else 256 << 20), hard),
        )


def build_reference():
    """Build reference drivers without adding dependencies to the library."""
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            ROOT / "benchmarks/Cargo.toml",
            "--target-dir",
            RUST,
        ],
        check=True,
        env=dict(os.environ, CMAKE_POLICY_VERSION_MINIMUM="3.5"),
    )


def build(sizes, directory=BUILD, extra=(), targets=()):
    """Keep reference dependencies outside the library and its install tree."""
    flags = [
        "-DPython3_EXECUTABLE=" + sys.executable,
        "-DBUILD_UNIT_TESTS=OFF",
        "-DBUILD_FUNCTIONAL_TESTS=OFF",
        "-DAKREON_CONVEX_BUILD_BENCHMARKS=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCONVEX_BENCH_SIZES=" + ";".join(map(str, sizes)),
    ]
    if path := os.getenv("LINALG_SOURCE"):
        flags.append(
            "-DFETCHCONTENT_SOURCE_DIR_AKREON_LINALG=" + str(Path(path).resolve())
        )
    subprocess.run(["cmake", "-S", ROOT, "-B", directory, *flags, *extra], check=True)
    selection = ["--target", *targets] if targets else []
    subprocess.run(["cmake", "--build", directory, "-j2", *selection], check=True)
    build_reference()


def replay_env(directory=BUILD):
    """Load allocation hooks only in a separate native replay process."""
    key, extension = (
        ("DYLD_INSERT_LIBRARIES", "dylib")
        if platform.system() == "Darwin"
        else ("LD_PRELOAD", "so")
    )
    return {**os.environ, key: str(directory / f"benchmarks/libconvex_heap.{extension}")}


def akreon(n, seed, tol, samples, profile=False):
    """Check complete, unique workloads before pairing by case name."""
    lines = subprocess.check_output(
        [BUILD / f"benchmarks/convex_bench_{n}", str(seed), str(tol), str(samples)],
        env=replay_env() if profile else None,
        text=True,
    ).splitlines()
    cases = [json.loads(line) for line in lines]
    expected = QP | {"Box LP", "Ball SOCP", "Quadratic bound QCQP"}
    if n <= 8:
        expected.add("PSD bounds SDP")
    if len(cases) != len(expected) or {c["name"] for c in cases} != expected:
        raise ValueError(f"Unexpected coverage for {n=} {seed=}")
    by_name = {case["name"]: case for case in cases}
    check_qp_factors(by_name["Dense QP"], by_name["Factored QP"])
    return cases


def reference(problem, solver, tol, samples):
    """Route only supported blocks to the compiled solver."""
    if not all(k in CAPABILITIES[solver] for k, _ in problem["cones"]):
        return dict(status="Unsupported", times=[])
    payload = dict(problem, tol=tol, samples=samples)
    return json.loads(
        subprocess.check_output(
            [RUST / "release/convex-reference"],
            input=json.dumps(payload),
            env=None if samples else replay_env(),
            text=True,
        )
    )


def attach(result, memory):
    """Require identical probe solutions in the timing and replay processes."""
    if any(result[k] != memory[k] for k in ("iterations", "status", "x", "y")):
        raise ValueError("Allocation replay differs from timing probe")
    for key in ("allocations", "bytes"):
        result[key] = memory[key]


def collect(n, seed, target, samples, reverse):
    """Alternate timed sides. The reverse pass exports untimed inputs first."""
    import pipeline

    tol = target / 10
    cases = akreon(n, seed, tol, 0 if reverse else samples)
    profiles = {c["name"]: canonical(c)[1] for c in akreon(n, seed, tol, 0, True)}
    pairs = []
    for case in cases:
        problem, _ = canonical(case)
        comparisons = [("Canonical", "Clarabel", problem)]
        if case["name"] in QP:
            comparisons.extend(
                ("Native", solver, native(case)) for solver in CAPABILITIES
            )
        for family, solver, model in comparisons:
            result = reference(model, solver, tol, samples)
            validate(case, model, result, n, target)
            if result["status"] == "Solved":
                memory = reference(model, solver, tol, 0)
                attach(result, memory)
            pairs.append(
                dict(
                    name=case["name"],
                    size=n,
                    seed=seed,
                    family=family,
                    solver=solver,
                    reference=result,
                )
            )
        # Cost update is an objective-only subset of the End-to-end view.
        for mode in (
            ("fixed", "cost_update")
            if case["name"] in OBJECTIVE_UPDATE_CASES
            else ("fixed",)
        ):
            result = pipeline.reference(
                case, n, tol, samples, mode == "cost_update"
            )
            pipeline.check(case, result, n, target)
            pairs.append(
                dict(
                    name=case["name"],
                    size=n,
                    seed=seed,
                    family="End-to-end",
                    mode=mode,
                    solver="CVXPY + Clarabel",
                    reference=result,
                )
            )
    if reverse:
        cases = akreon(n, seed, tol, samples)
    results = {}
    projected = {}
    for case in cases:
        model, result = canonical(case)
        validate(case, model, result, n, target)
        if result["status"] == "Solved":
            attach(result, profiles[case["name"]])
        results[case["name"]] = result
        if case["name"] in QP:
            # Drop auxiliary variables and SOC multipliers for the native QP gate.
            if case["cones"][0] != ["nonnegative", 2 * n]:
                raise ValueError("Expected leading box rows")
            qp = dict(result, x=result["x"][:n], y=result["y"][: 2 * n])
            if result["status"] == "Solved":
                validate(case, native(case), qp, n, target)
            projected[case["name"]] = qp
    by_name = {case["name"]: case for case in cases}
    for pair in pairs:
        case = by_name[pair["name"]]
        family = pair["family"]
        if family == "End-to-end":
            mode = pair.get("mode", "fixed")
            if mode == "cost_update" and "update" not in case:
                raise ValueError(f"Missing objective-update result for {case['name']}")
            side = case["update" if mode == "cost_update" else "cold"]
            pipeline.check(case, side, n, target)
            pair["akreon"] = side
        else:
            pair["akreon"] = (projected if family == "Native" else results)[
                pair["name"]
            ]
        for key in ("akreon", "reference"):
            side = pair[key]
            if side["status"] == "Solved" and (
                len(side["times"]) != samples or min(side["times"]) <= 0
            ):
                raise ValueError("Incomplete timing samples")
    return pairs


def provenance(directory=BUILD, peers_to_record=("clarabel",)):
    """Record toolchains, pinned peers and local edits with the measurements."""

    def output(*cmd):
        return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()

    cpu = os.getenv("BENCH_CPU")
    if not cpu and platform.system() == "Darwin":
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    elif not cpu:
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
    cpu = cpu or platform.machine()
    lock = tomllib.loads((ROOT / "benchmarks/Cargo.lock").read_text())
    peers = [
        entry["name"] + " " + entry["version"]
        for entry in lock["package"]
        if entry["name"] in peers_to_record
    ]
    cache = dict(
        line.strip().split("=", 1)
        for line in (directory / "CMakeCache.txt").read_text().splitlines()
        if line.startswith(
            ("AKREON_LINALG_GIT_TAG:", "FETCHCONTENT_SOURCE_DIR_AKREON_LINALG:")
        )
    )
    source = cache.get("FETCHCONTENT_SOURCE_DIR_AKREON_LINALG:PATH")
    if source:
        folder = Path(source)
        revision = (
            output("git", "-C", folder, "rev-parse", "HEAD")
            if (folder / ".git").exists()
            else "local "
            + (folder / "CMakeLists.txt").read_text().split("project(")[1].split(")")[0]
        )
    else:
        revision = cache.get("AKREON_LINALG_GIT_TAG:STRING", "installed package")
    peers.append("Linalg " + revision)
    return dict(
        host=platform.platform(),
        cpu=cpu,
        peers=peers,
        compiler=(directory / "benchmarks/toolchain.txt").read_text(),
        rust=output("rustc", "--version"),
        revision=output("git", "rev-parse", "HEAD")
        + (
            " + local changes"
            if output(
                "git",
                "status",
                "--porcelain",
                "--",
                "benchmarks",
                "include",
                "CMakeLists.txt",
            )
            else ""
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--target", type=float, choices=[1e-6, 1e-9], default=1e-6)
    parser.add_argument("--parametric-ticks", type=int)
    parser.add_argument("--skip-parametric", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "out/benchmarks")
    args = parser.parse_args()
    sizes = args.sizes or (SIZES[:2] if args.smoke else SIZES)
    trials = args.trials if args.trials is not None else (3 if args.smoke else 20)
    parametric = not args.skip_parametric
    parametric_ticks = (
        args.parametric_ticks
        if args.parametric_ticks is not None
        else (8 if args.smoke else 1000)
    )
    if (
        trials < 1
        or args.seed < 0
        or args.seed + trials > 2**32
        or len(sizes) != len(set(sizes))
    ):
        parser.error("Use unique sizes, positive trials and uint32 seeds")
    if parametric and (parametric_ticks < 8 or parametric_ticks % 4):
        parser.error("Use at least eight parametric ticks in multiples of four")
    prepare_stack()
    extra = (
        ["-DCONVEX_PARAMETRIC=ON", "-DCONVEX_TRAJECTORY=OFF"]
        if parametric
        else ["-DCONVEX_PARAMETRIC=OFF", "-DCONVEX_TRAJECTORY=OFF"]
    )
    targets = (
        [
            "convex_heap",
            *(f"convex_bench_{n}" for n in sizes),
            *surrogate_targets(sizes),
        ]
        if parametric
        else []
    )
    build(sizes, extra=extra, targets=targets)
    import cvxpy, clarabel
    from threadpoolctl import threadpool_info

    metadata = provenance()
    metadata["peers"].extend(
        ["CVXPY " + cvxpy.__version__, "Python Clarabel " + clarabel.__version__]
    )
    pools = threadpool_info()
    if any(pool["num_threads"] != 1 for pool in pools):
        raise RuntimeError(f"Expected single-threaded libraries, found {pools}")
    metadata["pools"] = [(p["internal_api"], p["num_threads"]) for p in pools]
    rows = []
    for n in sizes:
        for i in range(trials):
            rows.extend(
                collect(n, args.seed + i, args.target, 101 if i == 0 else 1, i % 2)
            )
        print(f"Completed N={n}", flush=True)
    if parametric:
        import surrogate

        for n in sizes:
            for i in range(trials):
                rows.extend(
                    surrogate.collect_all(
                        n, parametric_ticks, args.seed + i, BUILD, args.target
                    )
                )
            print(f"Completed parametric N={n}", flush=True)
        if args.smoke:
            surrogate.verify_smoke(
                rows,
                sizes=sizes,
                ticks=parametric_ticks,
                seeds=[args.seed + i for i in range(trials)],
            )
    data = dict(
        target=args.target,
        **metadata,
        seed=args.seed,
        parametric_ticks=parametric_ticks if parametric else None,
        parametric_validation="scaled-inf-v1" if parametric else None,
        rows=rows,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(data, allow_nan=False))
    from report import render

    render(data, args.output / "index.html")
    print(args.output / "index.html")


if __name__ == "__main__":
    main()
