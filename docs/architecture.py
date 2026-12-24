# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0
"""Render direct project includes at group and header level with Clang and Graphviz."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HEADERS = Path("include/akreon/convex")
GROUPS = {
    "atom.hpp": "Expressions",
    "variable.hpp": "Expressions",
    "sum.hpp": "Expressions",
    "functions": "Expressions",
    "composed": "Expressions",
    "sets": "Constraints",
    "intersection.hpp": "Constraints",
    "inequality.hpp": "Constraints",
    "convex_traits.hpp": "Expression traits",
    "convex_problem.hpp": "Problem",
    "canonical_form_builder.hpp": "Canonical builder",
    "canonical_emission.hpp": "Canonical builder",
    "canonical_trace.hpp": "Canonical trace",
    "cone_block.hpp": "Cones",
    "cone_traits.hpp": "Cone traits",
    "cones": "Cones",
    "newton_storage.hpp": "Newton storage",
    "solver": "PD-IPM",
    "solver/newton_system.hpp": "Newton system",
    "solver/equality_coupling.hpp": "Newton system",
    "solver/pd_info.hpp": "Results and traces",
    "solver/pd_ipm_result.hpp": "Results and traces",
    "solver/pd_ipm_trace.hpp": "Results and traces",
    "solver_traits.hpp": "Solver policy",
    "solver_config.hpp": "Solver policy",
    "debug": "Results and traces",
}

# Select headers only. Clang supplies every arrow between them.
FOCUS = {
    "modeling": (
        "variable.hpp",
        "atom.hpp",
        "composed/quad_form.hpp",
        "functions/square.hpp",
        "functions/norm.hpp",
        "sets/lmi.hpp",
        "sets/convex_set.hpp",
        "cones/soc.hpp",
        "cones/psd_cone.hpp",
        "canonical_form_builder.hpp",
        "convex_traits.hpp",
    ),
    "canonicalization": (
        "convex_problem.hpp",
        "canonical*.hpp",
        "cone_block.hpp",
        "cone_traits.hpp",
        "convex_traits.hpp",
        "inequality.hpp",
        "newton_storage.hpp",
    ),
    "cones": ("cones/*.hpp", "cone_traits.hpp", "cone_block.hpp"),
    "solver": (
        "solver/pd_ipm.hpp",
        "solver/pred_corr.hpp",
        "solver/newton*.hpp",
        "solver/equality_coupling.hpp",
        "solver/residual_state.hpp",
        "solver/pd_ipm_result.hpp",
        "solver/pd_ipm_trace.hpp",
        "newton_storage.hpp",
        "convex_problem.hpp",
    ),
}


def group(header):
    """Group by responsibility, omitting the umbrella from the overview."""
    if str(header) == "convex.hpp":
        return None
    for key in (str(header), header.parts[0]):
        if key in GROUPS:
            return GROUPS[key]
    raise ValueError(f"Assign {header} to an architecture group")


def dependencies(linalg_include):
    """Trace each header independently so include guards cannot hide edges."""
    headers = {
        path: path.relative_to(ROOT / HEADERS).as_posix()
        for path in (ROOT / HEADERS).rglob("*.hpp")
    }
    edges = set()
    for path, source in headers.items():
        trace = subprocess.run(
            [
                "clang++",
                "-std=c++2c",
                "-Iinclude",
                f"-I{linalg_include}",
                "-E",
                "-H",
                "-fshow-skipped-includes",
                "-o",
                "/dev/null",
                str(path),
            ],
            cwd=ROOT,
            stderr=subprocess.PIPE,
            text=True,
        )
        if trace.returncode:
            raise SystemExit(trace.stderr)
        # Clang prefixes direct includes with one dot, nested includes with more.
        for line in trace.stderr.splitlines():
            if line.startswith(". "):
                target = headers.get((ROOT / line[2:]).resolve())
                if target:
                    edges.add((source, target))
    return set(headers.values()), edges


def node_style(node):
    """Use the same colors for a group and its individual headers."""
    category = group(Path(node)) if node.endswith(".hpp") else node
    if category in {"Cone traits", "Cones"}:
        return ' [fillcolor="#ffedcb", color="#ae6818"]'
    if category in {"PD-IPM", "Newton system", "Newton storage"}:
        return ' [fillcolor="#e5ebff", color="#5369ab"]'
    if category in {"Results and traces", "Canonical trace", "Solver policy"}:
        return ' [fillcolor="#edf1f6", color="#8796a5"]'
    return ""


def render(output, nodes, edges, *, compact=False):
    """Render a stable selection of nodes and every edge between them."""
    graph = [
        "digraph Architecture {",
        'graph [bgcolor="white", pad=0.25, nodesep=0.4, ranksep=0.48]',
        'node [shape=box, style="rounded,filled", fontname="Helvetica", '
        'fillcolor="#e6f4f2", color="#268079", fontcolor="#123943", margin="0.18,0.10"]',
        'edge [color="#536c83", arrowsize=0.7]',
    ]
    for node in sorted(nodes):
        label = f' [label="{Path(node).name}"]' if compact else ""
        graph.append(f'"{node}"{node_style(node)}{label}')
    for source, target in sorted(edges):
        if source in nodes and target in nodes:
            graph.append(f'"{source}" -> "{target}"')
    graph.append("}")
    svg = subprocess.check_output(["dot", "-Tsvg"], input="\n".join(graph).encode())
    output.write_bytes(svg)


def main():
    """Derive the overview, full graph and focused views from one Clang pass."""
    docs = ROOT / "docs"
    images = docs / "images"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--linalg-include",
        type=Path,
        default=ROOT.parent / "akreon-linalg/include",
        help="Directory containing akreon/linalg (defaults to the sibling checkout)",
    )
    include = parser.parse_args().linalg_include.resolve()
    if not (include / "akreon/linalg/linalg.hpp").is_file():
        parser.error("Pass --linalg-include with the Linalg include directory")
    headers, edges = dependencies(include)
    images.mkdir(exist_ok=True)
    groups = {name: group(Path(name)) for name in headers}
    grouped = {(groups[a], groups[b]) for a, b in edges if groups[a] != groups[b]}
    views = {}
    for name, patterns in FOCUS.items():
        selected = set()
        for pattern in patterns:
            matches = {h for h in headers if Path(h).match(pattern)}
            if not matches:
                raise ValueError(f"No headers match {pattern} in {name}")
            selected.update(matches)
        views[name] = selected

    visible = {edge for edge in grouped if None not in edge}
    render(images / "architecture.svg", set(groups.values()) - {None}, visible)
    render(docs / "headers.svg", headers, edges)
    for name, selected in views.items():
        render(images / f"{name}.svg", selected, edges, compact=True)


if __name__ == "__main__":
    main()
