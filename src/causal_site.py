# src/causal_site.py
from __future__ import annotations

from typing import Dict, List, Tuple, Iterable, Optional

import math
import networkx as nx
import numpy as np

try:
    # Optional dependencies present in the full project
    from src.depth_metric import DepthMetric  # type: ignore
except Exception:  # pragma: no cover - optional
    DepthMetric = None  # type: ignore

try:
    from src.chart_atlas import ChartAtlas  # type: ignore
except Exception:  # pragma: no cover - optional
    ChartAtlas = None  # type: ignore


class LocalRule:
    """
    A deterministic local update rule λ_c : Π_{p→c} A_p → A_c.

    Implementation detail
    ---------------------
    We realise λ_c as λ_c = π_c ∘ μ_c where
    - μ_c concatenates predecessor tags into a unique integer index (injective);
    - π_c is a surjective "stabilising" quotient to the finite alphabet A_c via an affine map
      (α * idx + β) mod |A_c| with gcd(α, |A_c|) = 1 to ensure surjectivity.
    """
    def __init__(self, pred_order: Tuple[int, ...], pred_sizes: Tuple[int, ...], out_size: int, alpha: int, beta: int) -> None:
        self.pred_order = tuple(pred_order)
        self.pred_sizes = tuple(int(s) for s in pred_sizes)
        self.out_size = int(out_size)
        self.alpha = int(alpha)
        self.beta = int(beta)

    def __call__(self, pred_tags: Tuple[int, ...]) -> int:
        """
        Compute λ_c(pred_tags) ∈ A_c given an ordered tuple of predecessor tags.
        """
        if len(pred_tags) != len(self.pred_order):
            raise ValueError(f"Expected {len(self.pred_order)} predecessor tags, got {len(pred_tags)}")
        # μ_c: base-mixed concatenation to an injective index
        idx = 0
        for t, base in zip(pred_tags, self.pred_sizes):
            if not 0 <= t < base:
                raise ValueError(f"Tag {t} outside alphabet size {base}")
            idx = idx * base + t
        # π_c: affine mod to out alphabet
        return (self.alpha * idx + self.beta) % self.out_size

    @property
    def domain_size(self) -> int:
        prod = 1
        for m in self.pred_sizes:
            prod *= m
        return prod

    def degeneracy_sigma(self, exact_threshold: int = 100_000) -> int:
        """
        σ(c) := max_y |λ_c^{-1}(y)|, bounded by ceil( Π|A_p| / |A_c| ).
        If the domain is small, compute exactly by enumeration; otherwise return the ceiling bound.
        """
        dom = self.domain_size
        if dom == 0:
            return 1
        if dom > exact_threshold:
            return math.ceil(dom / self.out_size)
        # exact tally
        counts = [0] * self.out_size
        bases = list(self.pred_sizes)
        # iterate lexicographically
        def rec(i: int, acc: List[int]):
            if i == len(bases):
                val = self(tuple(acc))
                counts[val] += 1
                return
            for t in range(bases[i]):
                acc.append(t)
                rec(i+1, acc)
                acc.pop()
        rec(0, [])
        return max(counts)


class CausalSite:
    """
    Finite acyclic 'causal site' C (a layered DAG) plus finite tag alphabets and
    deterministic local rules λ_c for each site, implemented exactly as in the paper's
    §2–§3 (finite ancestry concatenation and stabilising quotient).

    Public attributes (stable API used by the rest of the code base)
    ----------------------------------------------------------------
    graph : nx.DiGraph
        Acyclic directed graph; edges only connect depth d to d+1 (unit-grade arrows).
    node_positions : Dict[int, np.ndarray]
        3D legacy positions for plotting; if a ChartAtlas is available we proxy to it.
    A : Dict[int, int]
        Finite alphabet size |A_c| attached to each site c.
    rules : Dict[int, LocalRule]
        Local deterministic maps λ_c consistent with the ordered predecessor lists.
    depth : Dict[int, int]
        Topological depth of each site.
    metric : DepthMetric | None
        Optional geometry helper instantiated if src.depth_metric is available.
    atlas : ChartAtlas | None
        Optional chart atlas instantiated if src.chart_atlas is available.
    rng : np.random.Generator
        Reproducible PRNG.
    config : Dict
        Configuration dictionary; missing keys are filled with sensible defaults.

    Observer/entropy helpers (from §8.4)
    ------------------------------------
    - successors(c): tuple of direct successors of c
    - minimal_hidden_layer(hidden): set of hidden nodes of minimal depth H_0
    - entropy_increment_constants(hidden): (H0, kappa0, c0) with
        κ0 := max_{h∈H0} max_{d∈Succ(h)} σ(d),
        c0 := floor(log2(|A_h|/κ0)).
    """

    def __init__(self, config: Optional[Dict] = None, seed: Optional[int] = None) -> None:
        self.config: Dict = self._with_defaults(config or {})
        self.rng: np.random.Generator = np.random.default_rng(seed)

        self.graph: nx.DiGraph = nx.DiGraph()
        self.node_positions: Dict[int, np.ndarray] = {}
        self.A: Dict[int, int] = {}
        self.rules: Dict[int, LocalRule] = {}
        self.depth: Dict[int, int] = {}

        # 1) generate DAG and enforce unit-grade arrows (depth increases by 1)
        print("Generating causal site graph...")
        self._generate_graph()

        # 2) assign finite alphabets |A_c|
        self._assign_alphabets()

        # 3) build deterministic local rules λ_c
        self._build_local_rules()

        # 4) geometry helpers (optional)
        self.metric = None
        self.atlas = None
        self._maybe_build_metric_and_atlas()

    # ------------------------------------------------------------------
    # Graph generation (unit-grade arrows; no isolated vertices)
    # ------------------------------------------------------------------
    def _with_defaults(self, user: Dict) -> Dict:
        # Deep-ish defaults with dotted access
        cfg = {
            "causal_site": {
                "layers": 5,
                "avg_nodes_per_layer": 6.0,
                "edge_probability": 0.6,
                "max_lookback_layers": 1,   # kept for compatibility; we enforce unit-grade
            },
            "tags": {
                "alphabet_sizes": [2],      # uniform q=2 unless overridden per-depth/per-node
                "max_out_degree_R": 4,      # cap on number of successors (R)
                "degeneracy_exact_threshold": 100_000,
            },
            "geometry": {
                "chart_k": 4,
                "gh_tol": 1e-3,
            },
        }
        # merge (shallow for two levels)
        for k, v in user.items():
            if isinstance(v, dict) and k in cfg:
                cfg[k].update(v)
            else:
                cfg[k] = v
        return cfg

    def _generate_graph(self) -> None:
        c = self.config["causal_site"]
        L = int(c.get("layers", 5))
        avg = float(c.get("avg_nodes_per_layer", 6.0))
        p = float(c.get("edge_probability", 0.6))
        R = int(self.config["tags"].get("max_out_degree_R", 4))

        # --- sample number of nodes per layer (≥1 each) ---
        layer_sizes: List[int] = []
        for ell in range(L):
            n = max(1, int(self.rng.poisson(lam=avg)))
            layer_sizes.append(n)

        # --- create nodes with layer metadata ---
        node_id = 0
        layers: List[List[int]] = []
        for depth in range(L):
            layer_nodes: List[int] = []
            for _ in range(layer_sizes[depth]):
                self.graph.add_node(node_id, depth=depth, layer=depth)
                self.depth[node_id] = depth
                layer_nodes.append(node_id)
                node_id += 1
            layers.append(layer_nodes)

        # --- add edges only from layer d to d+1 (unit-grade arrows) ---
        for d in range(L - 1):
            srcs = layers[d]
            tgts = layers[d + 1]
            for s in srcs:
                # ensure at least one successor (local non-terminality H6)
                chosen = []
                for t in tgts:
                    if self.rng.random() < p:
                        chosen.append(t)
                if not chosen:
                    chosen = [self.rng.choice(tgts)]
                # apply out-degree cap R by random sub-sampling
                if len(chosen) > R:
                    self.rng.shuffle(chosen)
                    chosen = chosen[:R]
                for t in chosen:
                    self.graph.add_edge(s, t)

        # --- ensure every non-root node has ≥1 predecessor (finite branching H3) ---
        for d in range(1, L):
            for t in layers[d]:
                preds = list(self.graph.predecessors(t))
                if not preds:
                    s = self.rng.choice(layers[d - 1])
                    self.graph.add_edge(s, t)

        # cache a stable predecessor order per node (sorted ids)
        for n in self.graph.nodes:
            preds = tuple(sorted(self.graph.predecessors(n)))
            self.graph.nodes[n]["pred_order"] = preds

        # legacy 3D positions (simple layered layout)
        pos2d = nx.spring_layout(self.graph, seed=int(self.rng.integers(0, 1<<31)), k=0.6, iterations=50)
        for nid, (x, y) in pos2d.items():
            self.node_positions[int(nid)] = np.array([float(x), float(y), float(self.depth[nid] / max(1, L-1))], dtype=float)

    # ------------------------------------------------------------------
    # Tags / local rules
    # ------------------------------------------------------------------
    def _assign_alphabets(self) -> None:
        tag_cfg = self.config["tags"]
        sizes = tag_cfg.get("alphabet_sizes", [2])
        # allow per-layer sizes like [2,2,4,4,8]; if shorter, repeat last
        def size_for_depth(d: int) -> int:
            if isinstance(sizes, (list, tuple)) and sizes:
                return int(sizes[min(d, len(sizes)-1)])
            return int(sizes) if isinstance(sizes, (int, float)) else 2

        for n in self.graph.nodes:
            q = max(2, int(size_for_depth(self.depth[n])))
            self.A[n] = q
            self.graph.nodes[n]["alphabet_size"] = q

    def _build_local_rules(self) -> None:
        exact_threshold = int(self.config["tags"].get("degeneracy_exact_threshold", 100_000))
        for c in self.graph.nodes:
            preds: Tuple[int, ...] = self.graph.nodes[c]["pred_order"]
            pred_sizes = tuple(self.A[p] for p in preds)
            out_size = self.A[c]

            if len(preds) == 0:
                # root layer: λ_c ignores input; choose identity on A_c (deterministic tag persistence)
                rule = LocalRule(pred_order=preds, pred_sizes=pred_sizes,
                                 out_size=out_size, alpha=1, beta=0)
            else:
                # choose α coprime with out_size to guarantee surjectivity
                # pick a random α ∈ [1, out_size-1] with gcd=1
                alpha = int(self.rng.integers(1, out_size))
                while math.gcd(alpha, out_size) != 1:
                    alpha = int(self.rng.integers(1, out_size))
                beta = int(self.rng.integers(0, out_size))
                rule = LocalRule(pred_order=preds, pred_sizes=pred_sizes,
                                 out_size=out_size, alpha=alpha, beta=beta)

            self.rules[c] = rule
            # store σ(c) as node attribute (exact or bounded)
            sigma = rule.degeneracy_sigma(exact_threshold=exact_threshold)
            self.graph.nodes[c]["sigma"] = int(sigma)

    # ------------------------------------------------------------------
    # Optional geometry helpers
    # ------------------------------------------------------------------
    def _maybe_build_metric_and_atlas(self) -> None:
        chart_k = int(self.config["geometry"].get("chart_k", 4))
        gh_tol = float(self.config["geometry"].get("gh_tol", 1e-3))

        if DepthMetric is not None:
            self.metric = DepthMetric(self.graph)
        else:
            self.metric = None  # pragma: no cover

        if ChartAtlas is not None and self.metric is not None:
            L_k = 2 ** (-chart_k)
            print(f"Building chart atlas with radius L_k={L_k} (k={chart_k})...")
            self.atlas = ChartAtlas(self, self.metric, chart_k, gh_tol)  # type: ignore
            # keep 3D positions in sync where available
            for nid in self.graph.nodes:
                p = self.atlas.position(nid)  # type: ignore
                self.node_positions[int(nid)] = np.asarray(p[:3], dtype=float)
            print("Chart atlas construction complete.")
        else:
            self.atlas = None  # pragma: no cover

    # ------------------------------------------------------------------
    # Exposed helpers used by other subsystems
    # ------------------------------------------------------------------
    def get_predecessors(self, nid: int) -> Tuple[int, ...]:
        """Return the ordered tuple of predecessors of a node (stable across runs)."""
        return tuple(self.graph.nodes[nid]["pred_order"])

    def successors(self, nid: int) -> Tuple[int, ...]:
        return tuple(sorted(self.graph.successors(nid)))

    # ------------------------------------------------------------------
    # Observer / entropy helpers (paper §8.4, Proposition 8.23)
    # ------------------------------------------------------------------
    def minimal_hidden_layer(self, hidden: Iterable[int]) -> List[int]:
        """
        Return the hidden nodes of minimal depth H0 (Standing Hyp. H5).

        Parameters
        ----------
        hidden : iterable of node ids treated as hidden by the observer.
        """
        hidden = list(set(int(h) for h in hidden))
        if not hidden:
            return []
        depths = [self.depth[h] for h in hidden]
        dmin = min(depths)
        return [h for h in hidden if self.depth[h] == dmin]

    def entropy_increment_constants(self, hidden: Iterable[int]) -> Tuple[List[int], int, int]:
        """
        Compute the constants (H0, κ0, c0) used in the deterministic Second Law bound:
            S_{t+1} - S_t ≥ c0,  where  c0 := floor( log2( |A_h| / κ0 ) ),
        with κ0 := max_{h∈H0} max_{d∈Succ(h)} σ(d).  (Eq. 8.22/Prop. 8.23)
        """
        H0 = self.minimal_hidden_layer(hidden)
        if not H0:
            return [], 1, 0
        kappa0 = 1
        for h in H0:
            succ = self.successors(h)
            if not succ:
                continue
            kappa_h = max(int(self.graph.nodes[d].get("sigma", 1)) for d in succ)
            kappa0 = max(kappa0, kappa_h)
        # use the worst-case (smallest) |A_h| across H0
        min_Ah = min(self.A[h] for h in H0)
        if kappa0 <= 0:
            kappa0 = 1
        ratio = float(min_Ah) / float(kappa0)
        if ratio <= 1.0:
            c0 = 0
        else:
            c0 = int(math.floor(math.log2(ratio)))
        # Ensure non-negative
        c0 = max(0, c0)
        return H0, int(kappa0), int(c0)

    # ------------------------------------------------------------------
    # Convenience: consistent evaluation of local rules
    # ------------------------------------------------------------------
    def evaluate_local_rule(self, node: int, pred_tags: Tuple[int, ...]) -> int:
        """
        Evaluate λ_node on a predecessor tag tuple. This uses the canonical predecessor
        order cached in the graph to match the rule's ordering.
        """
        rule = self.rules[node]
        return rule(pred_tags)
