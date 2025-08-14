# src/chsh_experiment.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Set, Tuple, List
from collections import deque

import numpy as np
import networkx as nx


# ----------------------------------------------------------------------------- #
# Local graph helpers
# ----------------------------------------------------------------------------- #
def _hop_ball(graph: nx.DiGraph, center: int, radius: int) -> Set[int]:
    """
    Undirected r-hop neighbourhood (a simple proxy for a local 'diamond').
    Returns the set of nodes within <= radius hops of `center`.
    """
    c = int(center)
    if radius <= 0:
        return {c}
    seen: Set[int] = {c}
    frontier: Set[int] = {c}
    for _ in range(int(radius)):
        nxt: Set[int] = set()
        for u in frontier:
            # treat edges as undirected for locality
            for v in graph.predecessors(u):
                vv = int(v)
                if vv not in seen:
                    seen.add(vv)
                    nxt.add(vv)
            for v in graph.successors(u):
                vv = int(v)
                if vv not in seen:
                    seen.add(vv)
                    nxt.add(vv)
        if not nxt:
            break
        frontier = nxt
    return seen


def _spacelike_nodes(graph: nx.DiGraph, a: int, b: int) -> bool:
    """
    Return True iff there is no directed path a→…→b and none b→…→a.
    """
    try:
        if nx.has_path(graph, a, b):
            return False
    except nx.NetworkXNoPath:
        pass
    try:
        if nx.has_path(graph, b, a):
            return False
    except nx.NetworkXNoPath:
        pass
    return True


def _reachable_successors(graph: nx.DiGraph, sources: Iterable[int]) -> Set[int]:
    """
    Directed BFS over successors starting from `sources`.
    """
    q: deque[int] = deque()
    seen: Set[int] = set()
    for s in sources:
        ss = int(s)
        seen.add(ss)
        q.append(ss)
    while q:
        u = q.popleft()
        for v in graph.successors(u):
            vv = int(v)
            if vv not in seen:
                seen.add(vv)
                q.append(vv)
    return seen


def _spacelike_sets(graph: nx.DiGraph, A: Set[int], B: Set[int]) -> bool:
    """
    Return True iff there is no directed path from any a∈A to any b∈B
    AND no directed path from any b∈B to any a∈A.
    """
    if not A or not B:
        return True
    if A & B:
        return False
    reach_A = _reachable_successors(graph, A)
    if any(b in reach_A for b in B):
        return False
    reach_B = _reachable_successors(graph, B)
    if any(a in reach_B for a in A):
        return False
    return True


# ----------------------------------------------------------------------------- #
# Settings
# ----------------------------------------------------------------------------- #
@dataclass
class CHSHSettings:
    """
    Controls the CHSH sampling and local observable.
    All fields have defaults; only a subset is passed from export_data.py.
    """
    ball_radius: int = 2
    pairs_per_measurement: int = 64
    observable: str = "parity"   # currently only 'parity' is supported (±1)
    # phase offsets (integers mod q) for the four settings
    a_offset: int = 0
    a_prime_offset: int = 1
    b_offset: int = 0
    b_prime_offset: int = 1
    # Internal robustness knobs (kept with defaults for API compatibility)
    max_trials: int = 256        # max attempts to find a valid spacelike pair per sample
    use_observer_slice: bool = True  # restrict regions to layer>0
    endpoint_mode: str = "deepest"   # 'deepest' or 'seed'; choose the evaluation point in the ball


# ----------------------------------------------------------------------------- #
# Experiment
# ----------------------------------------------------------------------------- #
class CHSHExperiment:
    """
    Deterministic CHSH experiment on a finite acyclic causal site.

    For each spacelike pair (A,B), build local regions as r-hop neighbourhoods
    and evaluate commuting ±1 observables that depend only on tags inside those
    regions. We average the four products to obtain (E_ab, E_ab', E_a'b, E_a'b'),
    and form S = E_ab + E_ab' + E_a'b - E_a'b'.
    """

    def __init__(self, site, settings: Optional[CHSHSettings] = None):
        self.site = site
        self.graph: nx.DiGraph = site.graph
        # RNG used only for sampling spacelike seeds (the dynamics itself is deterministic)
        self.rng: np.random.Generator = getattr(site, "rng", np.random.default_rng(0))
        self.settings = settings or CHSHSettings()

        # Layers (default to 0 if missing); observer slice = layer > 0
        self._layer_of: Dict[int, int] = {
            int(n): int(meta.get("layer", 0))
            for n, meta in self.graph.nodes(data=True)
        }
        if self.settings.use_observer_slice:
            obs_nodes = [n for n, L in self._layer_of.items() if L > 0]
        else:
            obs_nodes = [int(n) for n in self.graph.nodes]

        if not obs_nodes:
            # fall back to all nodes if metadata is missing
            obs_nodes = [int(n) for n in self.graph.nodes]

        self._observer_nodes: np.ndarray = np.array(sorted(obs_nodes), dtype=np.int64)

    # -------------------------- local observable -------------------------- #
    def _eval_point(self, region: Set[int]) -> int:
        """
        Choose a deterministic representative node inside `region`.
        Default: the deepest node by layer (ties -> lowest id).
        """
        if not region:
            # convention: empty region -> +1 outcome downstream
            return -1  # sentinel; caller handles empty region
        mode = self.settings.endpoint_mode.lower()
        if mode == "seed":
            # Not having direct access to seed here; the caller ensures that the
            # seed is included as the max-layer element when radius=0.
            # Fall through to 'deepest' which is deterministic and equivalent when r=0.
            pass
        # deepest by 'layer'; tie-breaker by id
        return max(region, key=lambda n: (self._layer_of.get(int(n), 0), -int(n)))

    def _observable_region(self, state: np.ndarray, region: Set[int], offset: int, q: int) -> int:
        """
        Deterministic ±1 observable for a region:
        take the (tag + offset) mod q at a deterministic endpoint in the region,
        return +1 if even, -1 if odd (parity).
        """
        if self.settings.observable != "parity":
            raise ValueError("Only 'parity' observable is implemented.")
        if not region:
            return +1  # neutral default for degenerate region
        node = self._eval_point(region)
        if node == -1:
            return +1
        tag = int(state[int(node)])
        bit = ((tag + int(offset)) % int(q)) & 1
        return +1 if bit == 0 else -1

    # ----------------------------- sampling ------------------------------- #
    def _pick_spacelike_pair(self) -> Optional[Tuple[int, int]]:
        """
        Sample two *observer* nodes that are spacelike to one another.
        """
        nodes = self._observer_nodes
        if nodes.size < 2:
            return None
        for _ in range(int(self.settings.max_trials)):
            a, b = self.rng.choice(nodes, size=2, replace=False)
            a, b = int(a), int(b)
            if _spacelike_nodes(self.graph, a, b):
                return a, b
        return None

    # --------------------------- main measurement ------------------------- #
    def measure(self, state: np.ndarray, q: Optional[int] = None) -> Dict[str, float]:
        """
        Estimate the CHSH S-value by averaging over randomly sampled spacelike pairs.

        Returns:
            {
              "S": float,
              "Eab": float, "Eabp": float, "Eapb": float, "Eapbp": float
            }
        """
        # Alphabet size q (required for parity offsets)
        q_eff = int(q if q is not None else getattr(self.site, "config", {}).get("tags", {}).get("alphabet_size_q", 2))
        s = self.settings

        sums = {"ab": 0.0, "abp": 0.0, "apb": 0.0, "apbp": 0.0}
        used = 0

        trials = max(1, int(s.pairs_per_measurement))
        for _ in range(trials):
            seeds = self._pick_spacelike_pair()
            if seeds is None:
                break
            a_seed, b_seed = seeds

            A = _hop_ball(self.graph, a_seed, max(0, int(s.ball_radius)))
            B = _hop_ball(self.graph, b_seed, max(0, int(s.ball_radius)))

            # Restrict to observer slice if requested
            if s.use_observer_slice:
                A = {n for n in A if self._layer_of.get(int(n), 0) > 0}
                B = {n for n in B if self._layer_of.get(int(n), 0) > 0}

            # Regions must be disjoint and *setwise spacelike*
            if not A or not B:
                continue
            if not _spacelike_sets(self.graph, A, B):
                continue

            # Evaluate four local ±1 observables (commuting by construction)
            A_a  = self._observable_region(state, A, s.a_offset,        q_eff)
            A_ap = self._observable_region(state, A, s.a_prime_offset,  q_eff)
            B_b  = self._observable_region(state, B, s.b_offset,        q_eff)
            B_bp = self._observable_region(state, B, s.b_prime_offset,  q_eff)

            sums["ab"]   += A_a  * B_b
            sums["abp"]  += A_a  * B_bp
            sums["apb"]  += A_ap * B_b
            sums["apbp"] += A_ap * B_bp
            used += 1

        if used == 0:
            # No valid spacelike pairs this tick
            nan = float("nan")
            return {"S": nan, "Eab": nan, "Eabp": nan, "Eapb": nan, "Eapbp": nan}

        Eab   = sums["ab"]   / used
        Eabp  = sums["abp"]  / used
        Eapb  = sums["apb"]  / used
        Eapbp = sums["apbp"] / used
        S = Eab + Eabp + Eapb - Eapbp

        return {
            "S": float(S),
            "Eab": float(Eab),
            "Eabp": float(Eabp),
            "Eapb": float(Eapb),
            "Eapbp": float(Eapbp),
        }
