# src/particle_detector.py
from __future__ import annotations

"""
Particle detection and tracking consistent with the causal‑site model.

Public API (backwards‑compatible with the suite):
    det = ParticleDetector(site, sm, CONFIG)
    live = det.detect(state, t)   # -> {pid: Particle, ...}
    det.archive                   # retired particles (dict)
    each Particle has .lifetime   # used by dashboards

Design summary
--------------
* Nodes whose **ancestry signatures** changed at tick t are "active".
* Active nodes are clustered by connected components (undirected).
* Clusters are matched tick‑to‑tick by IoU of node sets; matched tracks
  persist, unmatched old tracks retire to `archive`, unmatched new clusters
  create new particles.
* Each cluster has a **stable cluster signature**; we estimate its period as
  the gcd of gaps between signature recurrences (approximating Def. 8.6 /
  Lem. 8.13).  No randomness is used at detection time.

References in your codebase/papers:
- Original detector used ancestry signatures + components (this keeps it),
  but restores the `.detect(...)` API and `archive`/`lifetime` your logger expects.  # export_data.py
- Indecomposable ↔ connected component and persistence under T (Part I §§7–8).  # paper
"""

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import hashlib
import math
import warnings

import networkx as nx
import numpy as np


# ------------------------------- optional helpers ---------------------------------- #

try:
    # If the project provides a specialised clustering routine, use it.
    from src.utils.graph_algorithms import find_connected_clusters as _ext_find_clusters  # type: ignore
except Exception:  # pragma: no cover
    _ext_find_clusters = None  # type: ignore


def _fallback_find_connected_clusters(graph: nx.DiGraph, active_nodes: Iterable[int]) -> List[FrozenSet[int]]:
    """Return connected components (undirected) of the subgraph induced by `active_nodes`."""
    nodes = {int(n) for n in active_nodes}
    if not nodes:
        return []
    und = graph.to_undirected(as_view=True)
    sub = und.subgraph(nodes)
    return [frozenset(comp) for comp in nx.connected_components(sub)]


def find_connected_clusters(graph: nx.DiGraph, active_nodes: Iterable[int]) -> List[FrozenSet[int]]:
    """Thin wrapper that prefers a project-level implementation if available."""
    if _ext_find_clusters is not None:
        try:
            return _ext_find_clusters(graph, active_nodes)  # type: ignore
        except Exception:
            pass
    return _fallback_find_connected_clusters(graph, active_nodes)


# -------------------------------- hashing utilities -------------------------------- #

def _hash_bytes(parts: Sequence[bytes]) -> bytes:
    """Deterministic short hash for tuples of byte strings."""
    h = hashlib.blake2b(digest_size=16)
    h.update(b"v2")
    for p in parts:
        h.update(len(p).to_bytes(4, "little", signed=False))
        h.update(p)
    return h.digest()


def _node_sig(tag_value: int, pred_sigs: Sequence[bytes]) -> bytes:
    """
    Hash the (tag, predecessor signatures) with an order‑independent reduction
    over predecessors, consistent with commutative concatenation on paths.
    """
    ps = tuple(sorted(pred_sigs))
    tag_bytes = int(tag_value).to_bytes(8, "little", signed=True)
    return _hash_bytes((b"node", tag_bytes) + ps)


def _cluster_sig(node_ids: Iterable[int], node_sigs: Dict[int, bytes]) -> bytes:
    """Hash a cluster as the multiset of its node signatures (order‑independent)."""
    sigs = tuple(sorted(node_sigs[n] for n in sorted(node_ids)))
    return _hash_bytes((b"cluster",) + sigs)


# ------------------------------------ datatypes ------------------------------------ #

@dataclass(frozen=True)
class Particle:
    id: int
    period: int
    nodes: FrozenSet[int]
    birth_tick: int
    last_tick: int
    kinematics: Dict[str, Any] = field(default_factory=dict)

    @property
    def lifetime(self) -> int:
        # Used by export_data summaries; not included in __dict__ for JSON
        return int(self.last_tick - self.birth_tick + 1)


# ------------------------------- period estimation --------------------------------- #

class PeriodEstimator:
    """
    Maintains gcd of recurrence gaps for a stable cluster signature.
    """
    def __init__(self) -> None:
        self._last_seen: Dict[bytes, int] = {}
        self._gcd_gap: Dict[bytes, int] = {}

    def update(self, cluster_sig: bytes, tick: int) -> int:
        prev = self._last_seen.get(cluster_sig)
        if prev is None:
            self._last_seen[cluster_sig] = tick
            self._gcd_gap.setdefault(cluster_sig, 0)
            return 1
        gap = max(1, tick - prev)
        self._last_seen[cluster_sig] = tick
        if self._gcd_gap.get(cluster_sig, 0) == 0:
            self._gcd_gap[cluster_sig] = gap
        else:
            self._gcd_gap[cluster_sig] = math.gcd(self._gcd_gap[cluster_sig], gap)
        return max(1, self._gcd_gap[cluster_sig])


# -------------------------------- kinematics helper -------------------------------- #

def _position_from_site(site: Any, nid: int) -> np.ndarray:
    """
    Return an embedding for a node. Prefer atlas.position(nid) if available; else
    fallback to site.node_positions[nid]; else a 3D zero vector.
    """
    try:
        if hasattr(site, "atlas") and site.atlas is not None:
            p = site.atlas.position(int(nid))
            return np.asarray(p, dtype=float).reshape(-1)
    except Exception:
        pass

    try:
        if hasattr(site, "node_positions"):
            p = site.node_positions[int(nid)]
            return np.asarray(p, dtype=float).reshape(-1)
    except Exception:
        pass

    return np.zeros(3, dtype=float)


try:
    from src.kinematics import calculate_kinematics as _ext_calculate_kinematics  # type: ignore
except Exception:  # pragma: no cover
    _ext_calculate_kinematics = None  # type: ignore


def _fallback_calculate_kinematics(
    particle: Particle,
    site: Any,
    prev_particle: Optional[Particle],
) -> Dict[str, Any]:
    """
    Lightweight kinematics:
    - centroid: mean of node embeddings
    - radius_rms: RMS distance to centroid
    - velocity/speed: finite difference if prev centroid exists
    - mass_depth_sum: sum of 'depth' labels if present, else node count
    """
    pts = np.stack([_position_from_site(site, nid) for nid in particle.nodes], axis=0)
    centroid = pts.mean(axis=0)
    diffs = pts - centroid
    radius = float(np.sqrt((diffs * diffs).sum(axis=1).mean()))

    kin: Dict[str, Any] = {
        "centroid": centroid,
        "radius_rms": radius,
        "num_nodes": len(particle.nodes),
    }

    if prev_particle is not None and prev_particle.kinematics.get("centroid") is not None:
        dt = max(1, particle.last_tick - prev_particle.last_tick)
        vel = (centroid - np.asarray(prev_particle.kinematics["centroid"])) / float(dt)
        kin["velocity"] = vel
        kin["speed"] = float(np.linalg.norm(vel))
    else:
        kin["velocity"] = np.zeros_like(centroid)
        kin["speed"] = 0.0

    try:
        depth_sum = 0
        for nid in particle.nodes:
            d = int(site.graph.nodes[int(nid)].get("depth", 0)) if hasattr(site, "graph") else 0
            depth_sum += d
        kin["mass_depth_sum"] = depth_sum
    except Exception:
        kin["mass_depth_sum"] = len(particle.nodes)

    return kin


def calculate_kinematics(
    particle: Particle,
    site: Any,
    prev_particle: Optional[Particle],
) -> Dict[str, Any]:
    if _ext_calculate_kinematics is not None:
        try:
            return _ext_calculate_kinematics(
                particle,
                getattr(site, "atlas", None),
                getattr(site, "metric", None),
                prev_particle,
            )  # type: ignore
        except Exception:
            pass
    return _fallback_calculate_kinematics(particle, site, prev_particle)


# ----------------------------------- detector -------------------------------------- #

class ParticleDetector:
    """
    Tracks particles tick‑to‑tick based on ancestry‑signature changes.

    Constructor (compatibility with suite):
        ParticleDetector(site, sm=None, config=None, match_iou_threshold=0.5, retire_patience=1)

    Public attributes:
        active  : Dict[int, Particle]   # live tracks at current tick
        archive : Dict[int, Particle]   # retired tracks (persisted)

    Public method:
        detect(state: np.ndarray, tick: int) -> Dict[int, Particle]
    """

    def __init__(
        self,
        site: Any,
        sm: Optional[Any] = None,
        config: Optional[Dict[str, Any]] = None,
        match_iou_threshold: float = 0.5,
        retire_patience: int = 1,
        *args,
        **kwargs,
    ) -> None:
        # Keep compatibility with older signatures that passed extra arguments
        if args or kwargs:
            warnings.filterwarnings("ignore", message="Unused args for ParticleDetector")

        self.site = site
        self.graph: nx.DiGraph = getattr(site, "graph", nx.DiGraph())
        self.match_iou_threshold = float(match_iou_threshold)
        self.retire_patience = int(retire_patience)

        # Node -> index mapping into the `state` array.
        # Prefer StateManager (aligned to sm.nodes); fallback to identity if plausible.
        self._index_of: Dict[int, int] = {}
        if sm is not None and hasattr(sm, "nodes"):
            self._index_of = {int(n): i for i, n in enumerate(getattr(sm, "nodes"))}
        elif hasattr(site, "node_to_index"):
            self._index_of = {int(k): int(v) for k, v in getattr(site, "node_to_index").items()}  # type: ignore
        # else: lazily infer on first detect() call if indices look identical to ids

        # Per-node ancestry signatures (bytes) at previous tick
        self._prev_node_sig: Dict[int, bytes] = {}

        # Tracking state
        self.active: Dict[int, Particle] = {}
        self.archive: Dict[int, Particle] = {}
        self._last_seen_tick: Dict[int, int] = {}
        self._next_pid = 1

        # Period estimator keyed by cluster signature
        self._period = PeriodEstimator()

        # Previous clusters at last update: List[(pid, period, nodes)]
        self._prev_clusters: List[Tuple[int, int, FrozenSet[int]]] = []

    # ------------------------------ helpers ------------------------------ #

    def _maybe_build_identity_index(self, state_len: int) -> None:
        """If no index map yet, and node ids look like 0..N-1 with N=len(state), assume identity."""
        if self._index_of:
            return
        try:
            nodes = sorted(int(n) for n in self.graph.nodes)
            if nodes and nodes[0] == 0 and nodes[-1] == len(nodes) - 1 and len(nodes) == state_len:
                self._index_of = {n: n for n in nodes}
        except Exception:
            # Leave empty; any access without mapping will raise a KeyError (better than silent misindex)
            pass

    def _tag_at(self, node: int, state: np.ndarray) -> int:
        idx = self._index_of.get(int(node))
        if idx is None:
            raise KeyError(
                f"No index mapping for node {node}; pass the StateManager to ParticleDetector so "
                "we can align node ids to state indices."
            )
        return int(state[idx])

    # ------------------------------- core API ---------------------------- #

    def detect(self, state: np.ndarray, tick: int) -> Dict[int, Particle]:
        """
        Update tracker with site‑wide tag values at the given tick and return live particles.
        """
        # Lazily adopt identity mapping if appropriate
        self._maybe_build_identity_index(len(state))

        # 1) Compute node ancestry signatures in topological order
        node_sig: Dict[int, bytes] = {}
        for nid in nx.topological_sort(self.graph):
            nid_int = int(nid)
            pred_sigs = [node_sig[int(p)] for p in self.graph.predecessors(nid_int)]
            tag_val = self._tag_at(nid_int, state)
            node_sig[nid_int] = _node_sig(tag_val, pred_sigs)

        # 2) Active set = nodes whose ancestry signature changed this tick
        if not self._prev_node_sig:
            active_nodes = set(node_sig.keys())  # bootstrap: everything is "new"
        else:
            active_nodes = {n for n, s in node_sig.items() if self._prev_node_sig.get(n) != s}

        # 3) Connected components of the active set (indecomposable supports)
        curr_components = find_connected_clusters(self.graph, active_nodes)

        # 4) Build current cluster list with period estimates
        curr_clusters: List[Tuple[int, FrozenSet[int], bytes]] = []
        for comp in curr_components:
            sig = _cluster_sig(comp, node_sig)
            period = self._period.update(sig, tick)
            curr_clusters.append((period, comp, sig))

        # 5) Greedy IoU matching vs previous clusters
        prev = list(self._prev_clusters)  # [(pid, period, nodes)]
        matches: List[Tuple[int, int, float]] = []  # (prev_i, curr_j, iou)

        def iou(a: FrozenSet[int], b: FrozenSet[int]) -> float:
            inter = len(a & b)
            if inter == 0:
                return 0.0
            union = len(a | b)
            return inter / float(union)

        scored_pairs: List[Tuple[float, int, int]] = []
        for i, (pid, p_period, p_nodes) in enumerate(prev):
            for j, (c_period, c_nodes, _) in enumerate(curr_clusters):
                scored_pairs.append((iou(p_nodes, c_nodes), i, j))
        scored_pairs.sort(reverse=True)

        used_prev: Set[int] = set()
        used_curr: Set[int] = set()
        for score, i, j in scored_pairs:
            if score < self.match_iou_threshold:
                break
            if i in used_prev or j in used_curr:
                continue
            used_prev.add(i)
            used_curr.add(j)
            matches.append((i, j, score))

        prev_unmatched = [i for i in range(len(prev)) if i not in used_prev]
        curr_unmatched = [j for j in range(len(curr_clusters)) if j not in used_curr]

        # 6) Update matched particles
        for i, j, _score in matches:
            pid, prev_period, prev_nodes = prev[i]
            cur_period, cur_nodes, _cur_sig = curr_clusters[j]
            birth = self.active[pid].birth_tick if pid in self.active else tick
            kin = calculate_kinematics(
                Particle(pid, cur_period, cur_nodes, birth, tick, {}),
                self.site,
                self.active.get(pid),
            )
            self.active[pid] = Particle(pid, cur_period, cur_nodes, birth, tick, kin)
            self._last_seen_tick[pid] = tick

        # 7) Retire unmatched previous particles if patience exceeded (move to archive)
        for i in prev_unmatched:
            pid, p_period, p_nodes = prev[i]
            last_seen = self._last_seen_tick.get(pid, tick - 1)
            if tick - last_seen > self.retire_patience:
                if pid in self.active:
                    self.archive[pid] = self.active.pop(pid)

        # 8) Create new particles for unmatched current clusters
        for j in curr_unmatched:
            cur_period, cur_nodes, _cur_sig = curr_clusters[j]
            pid = self._next_pid
            self._next_pid += 1
            kin = calculate_kinematics(
                Particle(pid, cur_period, cur_nodes, tick, tick, {}),
                self.site,
                None,
            )
            self.active[pid] = Particle(pid, cur_period, cur_nodes, tick, tick, kin)
            self._last_seen_tick[pid] = tick

        # 9) Stash current clusters as "previous" for next tick with assigned pids
        next_prev: List[Tuple[int, int, FrozenSet[int]]] = []
        matched_curr_to_pid: Dict[int, int] = {j: prev[i][0] for i, j, _ in matches}
        for j, (cur_period, cur_nodes, _cur_sig) in enumerate(curr_clusters):
            if j in matched_curr_to_pid:
                pid = matched_curr_to_pid[j]
            else:
                # newly created now
                pid = None
                for _pid, P in self.active.items():
                    if P.last_tick == tick and P.nodes == cur_nodes:
                        pid = _pid
                        break
                if pid is None:
                    pid = self._next_pid
                    self._next_pid += 1
            next_prev.append((int(pid), int(cur_period), cur_nodes))
        self._prev_clusters = next_prev

        # 10) Cache node signatures
        self._prev_node_sig = node_sig

        return dict(self.active)
