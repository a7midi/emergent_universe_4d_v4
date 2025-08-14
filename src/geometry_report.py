#!/usr/bin/env python3
"""
geometry_report.py
──────────────────
Comprehensive static-geometry probe for the Emergent‑Universe suite, with
small library hooks used by runtime analytics.

Two usage modes
===============
1) CLI mode
   ----------
   Reads the static substrate exported by `export_data.py` at
   `results/static_universe.json`, computes simple per‑depth shell statistics,
   and saves a few PNG plots (plus an optional mini‑HTML page). This is
   intentionally lightweight: it only needs the JSON dump (no simulator).

   Examples:
       $ python -m src.geometry_report
       $ python -m src.geometry_report --input results/static_universe.json --out results/plots --html geom.html

2) Library mode
   -------------
   Provides curvature proxies that align with the paper's Part II “G” layer
   (emergent geometry) while staying computationally cheap during simulation:

     • curvature_proxy(site) -> float
         A global scalar obtained by averaging a per‑node curvature proxy.

     • curvature_per_node(site, k) -> np.ndarray of shape [N]
         A coarse‑scale per‑node curvature proxy at hop radius k.

   The construction mirrors the text: curvature is monotone in local branching
   (more branching ⇒ more negative curvature). Our proxy realises this as the
   **degree‑deficit** within a hop ball:
       κ_k(u)  :=  R_cap  −  mean_out_degree( Ball_k(u) ),
   with R_cap taken from configuration (causal_site.max_successors_R) if set,
   or otherwise from the empirical maximum out‑degree in the DAG.

   This is stable under the RG coarse‑graining used elsewhere in the suite:
   increasing k simply averages the branching over a larger neighbourhood.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import json
import math
import pathlib

import numpy as np
import networkx as nx

# Matplotlib is only needed for CLI plotting; import lazily in main()
plt = None  # type: ignore[var-annotated]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers shared by CLI + library
# ──────────────────────────────────────────────────────────────────────────────

def _as_undirected(graph: nx.DiGraph) -> nx.Graph:
    """Return an undirected view/copy of a DiGraph."""
    # Use a plain Graph to avoid modifying the original
    G = nx.Graph()
    G.add_nodes_from(graph.nodes(data=True))
    G.add_edges_from(graph.edges())
    return G


def _hop_ball(G: nx.Graph, center: int, radius: int) -> List[int]:
    """Nodes within ≤ radius undirected hops from `center` (including center)."""
    if radius <= 0:
        return [int(center)]
    seen = {int(center)}
    frontier = {int(center)}
    for _ in range(int(radius)):
        nxt: set[int] = set()
        for u in frontier:
            for v in G.neighbors(u):
                if v not in seen:
                    seen.add(int(v))
                    nxt.add(int(v))
        if not nxt:
            break
        frontier = nxt
    return list(sorted(seen))


def _out_degrees(graph: nx.DiGraph, nodes: Sequence[int]) -> np.ndarray:
    return np.asarray([graph.out_degree(n) for n in nodes], dtype=float)


def _degree_curvature_proxy(graph: nx.DiGraph, R_cap: Optional[int]) -> np.ndarray:
    """
    Per‑node proxy: κ(v) = R_cap − out_degree(v), returned in the node order of
    `graph.nodes`.
    """
    nodes = list(int(n) for n in graph.nodes())
    if not nodes:
        return np.zeros(0, dtype=float)
    out_deg = _out_degrees(graph, nodes)
    if R_cap is None or R_cap <= 0:
        R_cap = int(np.max(out_deg)) if out_deg.size else 0
    cap = float(R_cap)
    return (cap - out_deg).astype(float)


def curvature_per_node(site, k: int) -> np.ndarray:
    """
    Coarse‑scale degree‑deficit curvature proxy at hop radius `k`.

    Parameters
    ----------
    site : object
        Expected to expose `.graph` (nx.DiGraph) with node attribute 'layer'.
        If available, configuration is read from `site.config["causal_site"]["max_successors_R"]`
        to set the R_cap used in the proxy.
    k : int
        Hop radius for the neighbourhood ball. k=0 reduces to the raw
        out‑degree deficit R_cap − out_degree(v).

    Returns
    -------
    np.ndarray
        Array of shape [N] aligned with list(site.graph.nodes()).
    """
    if not hasattr(site, "graph"):
        raise TypeError("`site` must expose a .graph (nx.DiGraph).")
    graph: nx.DiGraph = site.graph  # type: ignore[assignment]

    # Cap from config if present, else empirical maximum
    R_cap: Optional[int] = None
    try:
        cfg = getattr(site, "config", None) or {}
        R_cap = int(((cfg or {}).get("causal_site", {}) or {}).get("max_successors_R", 0)) or None
    except Exception:
        R_cap = None

    if int(k) <= 0:
        return _degree_curvature_proxy(graph, R_cap)

    G = _as_undirected(graph)
    nodes = list(int(n) for n in graph.nodes())
    if not nodes:
        return np.zeros(0, dtype=float)

    # Precompute raw out‑degrees once
    out_deg = _out_degrees(graph, nodes)
    cap = float(R_cap if (R_cap is not None and R_cap > 0) else (int(np.max(out_deg)) if out_deg.size else 0))

    # Average the out‑degree over the hop‑ball around each node
    arr = np.zeros(len(nodes), dtype=float)
    index_of: Dict[int, int] = {n: i for i, n in enumerate(nodes)}
    for i, u in enumerate(nodes):
        ball = _hop_ball(G, u, int(k))
        if not ball:
            arr[i] = cap - out_deg[i]
        else:
            # Mean over the ball (include the centre)
            mean_out = float(np.mean([out_deg[index_of[v]] for v in ball]))
            arr[i] = cap - mean_out
    return arr


def curvature_proxy(site) -> float:
    """
    Global scalar curvature proxy for the current site.

    By default we use k = chart_scale_k from config.geometry if present,
    otherwise k=4. The scalar is the mean of κ_k(v) over all nodes v.

    Returns NaN if the site has no nodes.
    """
    try:
        cfg = getattr(site, "config", None) or {}
        k = int(((cfg or {}).get("geometry", {}) or {}).get("chart_scale_k", 4))
    except Exception:
        k = 4
    arr = curvature_per_node(site, k=k)
    return float(np.mean(arr)) if arr.size else float("nan")


# ──────────────────────────────────────────────────────────────────────────────
# CLI functions
# ──────────────────────────────────────────────────────────────────────────────

def _load_static_json(path: pathlib.Path) -> Tuple[Dict[int, Dict[str, float]], List[Tuple[int, int]]]:
    """
    Read static_universe.json.
    Returns ({node_id : {layer:int, position:[x,y,z]}}, edges as list of (u,v)).
    """
    data = json.loads(path.read_text())
    nodes = {int(k): {"layer": int(v["layer"]), "position": [float(a) for a in v["position"]]}
             for k, v in data.get("nodes", {}).items()}
    edges = [(int(u), int(v)) for (u, v) in data.get("edges", [])]
    return nodes, edges


def _group_by_depth(nodes: Mapping[int, Mapping[str, float]]) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    by_depth: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for nid, meta in nodes.items():
        d = int(meta["layer"])
        pos = np.asarray(meta["position"], dtype=float)
        by_depth.setdefault(d, []).append((int(nid), pos))
    return by_depth


def _diameter_within_layer(nodes_in_d: List[int], G_undirected: nx.Graph, sample_limit: int = 250) -> int:
    """
    Approximate the pairwise undirected hop diameter between nodes that *lie
    in the same depth*, but paths are allowed to travel through the full graph.
    If the layer has many nodes, sample up to `sample_limit` sources for speed.
    """
    if not nodes_in_d:
        return 0
    if len(nodes_in_d) <= sample_limit:
        sources = nodes_in_d
    else:
        rng = np.random.default_rng(12345)
        sources = list(rng.choice(nodes_in_d, size=sample_limit, replace=False))
    diam = 0
    nodes_in_d_set = set(nodes_in_d)
    for s in sources:
        # BFS lengths from s
        lengths = nx.single_source_shortest_path_length(G_undirected, s)
        # Only consider other nodes in the *same* layer for the diameter
        for t in nodes_in_d:
            if t == s:
                continue
            d = lengths.get(t, None)
            if d is not None and d > diam:
                diam = int(d)
    return diam


def _gh_drift(pts0: np.ndarray, pts1: np.ndarray) -> float:
    """
    A crude proxy for GH drift between two consecutive layers:
      RMS( sort(||x_i - mean0||) − sort(||y_j - mean1||) ).
    """
    if pts0.size == 0 or pts1.size == 0:
        return 0.0
    c0 = pts0.mean(axis=0)
    c1 = pts1.mean(axis=0)
    r0 = np.sort(np.linalg.norm(pts0 - c0, axis=1))
    r1 = np.sort(np.linalg.norm(pts1 - c1, axis=1))
    m = min(len(r0), len(r1))
    if m == 0:
        return 0.0
    # Compare the m central samples
    r0c = r0[:m]
    r1c = r1[:m]
    return float(np.sqrt(np.mean((r0c - r1c) ** 2)))


def compute_depth_stats(nodes: Mapping[int, Mapping[str, float]], edges: List[Tuple[int, int]]):
    """
    Compute per‑depth shell statistics for a static universe dump.

    Returns
    -------
    (depths, anisotropy, mean_radius, density, diameter, gh_drift)
    where each entry is a list aligned with sorted unique depths.
    """
    by_depth = _group_by_depth(nodes)
    depths: List[int] = []
    anisotropy: List[float] = []
    mean_radius: List[float] = []
    density: List[float] = []
    diameter: List[int] = []
    gh: List[float] = []

    # Build undirected view for diameters
    G = nx.DiGraph()
    G.add_nodes_from((n, {"layer": int(meta["layer"])}) for n, meta in nodes.items())
    G.add_edges_from(edges)
    GU = _as_undirected(G)

    prev_pts: Optional[np.ndarray] = None
    prev_mean_radius: Optional[float] = None

    for d in sorted(by_depth):
        pts = np.array([p for _, p in by_depth[d]], dtype=float)
        ids = [n for (n, _) in by_depth[d]]
        N = len(ids)

        centre = pts.mean(axis=0) if N else np.zeros(3, dtype=float)
        radii = np.linalg.norm(pts - centre, axis=1) if N else np.zeros(0, dtype=float)

        depths.append(int(d))
        # Anisotropy = standard deviation of radii
        anisotropy.append(float(np.std(radii)) if N else 0.0)
        mrad = float(np.mean(radii)) if N else 0.0
        mean_radius.append(mrad)

        # A rough density proxy per shell: N / (surface area ∝ r^2), fallback if r≈0
        den = float(N) / float(max(mrad ** 2, 1e-9))
        density.append(den)

        # Diameter within the slice (paths allowed through full graph)
        diameter.append(_diameter_within_layer(ids, GU))

        # GH drift to next layer will be computed when we have pts_next; here use prev
        if prev_pts is not None:
            gh.append(_gh_drift(prev_pts, pts))
        prev_pts = pts
        prev_mean_radius = mrad

    # GH drift has one fewer entries; pad with 0 at the end for plotting alignment
    if len(gh) < len(depths):
        gh.append(0.0)

    return depths, anisotropy, mean_radius, density, diameter, gh


def _ensure_out_dir(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_plot(x: Sequence[float], y: Sequence[float], title: str, path: pathlib.Path) -> None:
    global plt
    if plt is None:
        import matplotlib.pyplot as plt  # type: ignore[no-redef]
    plt.figure()
    plt.plot(list(x), list(y), marker="o")
    plt.xlabel("depth")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(str(path), dpi=144)
    plt.close()


def _write_html(path: pathlib.Path, images: List[Tuple[str, str]], title: str = "Geometry report") -> None:
    """Create a tiny standalone HTML page referencing images next to it."""
    try:
        from jinja2 import Template  # type: ignore
        tpl = Template("""<!doctype html>
<html>
<head><meta charset="utf-8"><title>{{ title }}</title>
<style>body{font-family:sans-serif;max-width:960px;margin:auto;padding:1rem;}
h1{font-size:1.4rem} figure{margin:1rem 0} figcaption{color:#444}</style></head>
<body>
<h1>{{ title }}</h1>
{% for fn, cap in images %}
<figure>
  <img src="{{ fn }}" alt="{{ cap }}" style="width:100%;height:auto"/>
  <figcaption>{{ cap }}</figcaption>
</figure>
{% endfor %}
</body></html>""")
        html = tpl.render(title=title, images=images)
    except Exception:
        # Minimal fallback without Jinja2
        imgs = "\n".join(
            f'<figure><img src="{fn}" alt="{cap}" style="width:100%;height:auto"/><figcaption>{cap}</figcaption></figure>'
            for fn, cap in images
        )
        html = f"<!doctype html><meta charset='utf-8'><title>{title}</title><h1>{title}</h1>{imgs}"
    path.write_text(html, encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Static geometry probe / report")
    ap.add_argument("--input", type=pathlib.Path, default=pathlib.Path("results/static_universe.json"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/plots"))
    ap.add_argument("--html", type=str, default="geometry_report.html", help="Write a tiny HTML page next to --input (use '-' to skip)")
    args = ap.parse_args(argv)

    nodes, edges = _load_static_json(args.input)
    depths, anisotropy, mean_radius, density, diameter, gh = compute_depth_stats(nodes, edges)

    out_dir = _ensure_out_dir(args.out)
    _save_plot(depths, anisotropy,   "Horizon anisotropy σ_d",            out_dir / "anisotropy.png")
    _save_plot(depths, mean_radius,  "Mean cosmic radius r̄_d",           out_dir / "mean_radius.png")
    _save_plot(depths, density,      "Node density proxy ρ_d",            out_dir / "density.png")
    _save_plot(depths, diameter,     "Largest causal diameter per slice", out_dir / "diameter.png")
    _save_plot(depths, gh,           "GH drift d→d+1 (RMS)",              out_dir / "gh_drift.png")

    if args.html and args.html != "-":
        imgs = [("anisotropy.png", "Horizon anisotropy σ_d"),
                ("mean_radius.png", "Mean cosmic radius r̄_d"),
                ("density.png",     "Node density proxy ρ_d"),
                ("diameter.png",    "Largest causal diameter per slice"),
                ("gh_drift.png",    "Gromov–Hausdorff drift proxy")]
        # HTML lives next to the input JSON by default
        _write_html(args.input.parent / args.html, imgs, args.input.name)


if __name__ == "__main__":
    main()
