#!/usr/bin/env python3
# src/rg_analysis.py
"""
RG analysis: estimating the Einstein–Memory coupling g_k
========================================================

Paper II (“G – Emergent geometry & Einstein–Memory relation”) introduces a
proportionality κ = g* · ρ_mem between a coarse curvature κ and the local
memory density ρ_mem, with g* a depth‑block constant. In the simulator we
expose a lightweight estimator at discrete hop scale k:

    g_k  :=  ⟨ κ_k(v) ⟩_v  /  ρ̂

where κ_k(v) is the per‑node curvature proxy at hop radius k (from
`src.geometry_report.curvature_per_node`) and ρ̂ is a robust average of
the per‑tick memory‑density series returned by the StateManager.

Both κ_k(v) and ρ̂ are dimensionless in our normalisation. The intent is not
to “prove the theorem numerically” but to provide a falsifiable, paper‑accurate
operational proxy that can validate trends (e.g. convergence of g_k across k).

Public API
----------
- estimate_g_k(site, memory_density, k) -> float
- estimate_g_series(site, memory_density, k_values) -> Dict[int, float]
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import networkx as nx


# ──────────────────────────────────────────────────────────────────────────────
# Local helpers
# ──────────────────────────────────────────────────────────────────────────────

def _as_undirected(graph: nx.DiGraph) -> nx.Graph:
    GU = nx.Graph()
    GU.add_nodes_from(graph.nodes(data=True))
    GU.add_edges_from(graph.edges())
    return GU


def _hop_ball(graph: nx.DiGraph, center: int, radius: int) -> Set[int]:
    """Nodes within <= radius hops from center, treating edges undirected."""
    GU = _as_undirected(graph)
    if radius <= 0:
        return {int(center)}
    seen = {int(center)}
    frontier = {int(center)}
    for _ in range(int(radius)):
        nxt: set[int] = set()
        for u in frontier:
            for v in GU.neighbors(u):
                if v not in seen:
                    seen.add(int(v))
                    nxt.add(int(v))
        if not nxt:
            break
        frontier = nxt
    return seen


def _degree_curvature_proxy(graph: nx.DiGraph, R_cap: Optional[int] = None) -> np.ndarray:
    """
    Fallback per‑node curvature proxy κ(v) = R_cap − out_degree(v).
    Returns array aligned with list(graph.nodes()).
    """
    nodes = list(int(n) for n in graph.nodes())
    if not nodes:
        return np.zeros(0, dtype=float)
    out_deg = np.asarray([graph.out_degree(n) for n in nodes], dtype=float)
    if R_cap is None or R_cap <= 0:
        R_cap = int(np.max(out_deg)) if out_deg.size else 0
    cap = float(R_cap)
    return (cap - out_deg).astype(float)


def _curvature_field(site, k: int) -> np.ndarray:
    """
    Obtain κ_k(v) either from geometry_report.curvature_per_node or via a
    degree‑deficit fallback using site.config['causal_site']['max_successors_R'].
    """
    nodes = list(site.graph.nodes)
    # Preferred: call the shared implementation (keeps semantics identical)
    try:
        from src.geometry_report import curvature_per_node  # expected signature (site, k) -> np.ndarray
        arr = curvature_per_node(site, int(k))
        arr = np.asarray(arr, dtype=float)
        if arr.shape[0] == len(nodes):
            return arr
    except Exception:
        pass
    # Fallback
    R_cap = None
    try:
        cfg = getattr(site, "config", None) or {}
        R_cap = int(((cfg or {}).get("causal_site", {}) or {}).get("max_successors_R", 0)) or None
    except Exception:
        R_cap = None
    return _degree_curvature_proxy(site.graph, R_cap=R_cap)


def _robust_mean(series: np.ndarray) -> float:
    """Mean after trimming 10% from each tail if length >= 20; else plain mean."""
    x = np.asarray(series, dtype=float)
    if x.ndim == 0:
        return float(x)
    n = x.size
    if n == 0:
        return float("nan")
    if n < 20:
        return float(np.mean(x))
    k = int(0.1 * n)
    xs = np.sort(x)
    xs = xs[k:-k] if (n - 2 * k) > 0 else xs
    return float(np.mean(xs))


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def estimate_g_k(site, memory_density: Sequence[float], k: int) -> float:
    """
    Estimate the Einstein–Memory proportionality constant at hop scale k.

    Parameters
    ----------
    site : object
        Exposes `.graph` (nx.DiGraph) and optionally `.config` for R_cap.
    memory_density : Sequence[float]
        The per‑tick density series from `StateManager.get_memory_density()`.
        We take a robust average ρ̂ over the observed window.
    k : int
        Hop radius for coarse curvature κ_k.

    Returns
    -------
    float
        g_k = mean_v κ_k(v) / ρ̂. Returns NaN if inputs are empty or degenerate.
    """
    # Average curvature at scale k
    kappa = _curvature_field(site, int(k))
    if kappa.size == 0:
        return float("nan")
    kappa_bar = float(np.mean(kappa))

    # Robust average of memory density
    rho_hat = _robust_mean(np.asarray(memory_density, dtype=float))
    if not np.isfinite(rho_hat) or rho_hat == 0.0:
        return float("nan")

    return kappa_bar / rho_hat


def estimate_g_series(site, memory_density: Sequence[float], k_values: Iterable[int]) -> Dict[int, float]:
    """
    Compute g_k for multiple k values; returns {k: g_k}.
    """
    out: Dict[int, float] = {}
    for k in k_values:
        try:
            out[int(k)] = float(estimate_g_k(site, memory_density, int(k)))
        except Exception:
            out[int(k)] = float("nan")
    return out
