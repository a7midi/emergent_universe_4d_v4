"""
state_manager.py

Deterministic tag–fusion state manager consistent with the
"finite acyclic causal site + deterministic update functor T"
model described across Parts I–III of the uploaded papers.

**What changed vs earlier drafts**
- The local update maps λ_c are now *static functions* of predecessor tags,
  fixed entirely by (seed, node id, q_c, predecessor ids), not by the order
  in which configurations happen to be encountered at runtime. This aligns
  with the requirement that a single deterministic functor T is fixed once
  and for all (no history-dependence).
- No runtime randomness is used; the only pseudo-randomness is compile-time
  derivation of integer coefficients from a SplitMix64-style mixer, solely
  to make the fixed λ_c look "generic" without violating determinism.
- Predecessor lists are sorted to make the ordered concatenation of inputs
  platform independent.
- The module remains side-effect free and provides a reproducible provenance
  signature for the whole λ-family.

Interface expectations for `site`:
- Prefer `site.get_predecessors(node_id) -> Iterable[int]`
- Otherwise `site.graph.predecessors(node_id)` will be used.

Public API (kept stable for drop‑in replacement):
- class StateManager(site, default_q=2, alphabet_sizes=None, seed=0, initial_state=None)
  .signature -> hex digest of all local λ_c seeds/coefficients
  .get_fusion_signature() -> same as .signature (back-compat)
  .tick -> current tick (int)
  .node_count -> number of nodes
  .predecessors(node) -> sorted tuple of predecessor ids
  .get_current_state() -> numpy array of current tags aligned with `nodes`
  .get_memory_density() -> numpy array of per-tick fraction of changed nodes
  .step() / .advance(k) / .reset(state)
"""

from __future__ import annotations

from typing import Dict, Tuple, Optional, Iterable, Mapping, Any

import hashlib
import numpy as np


# --------------------------------------------------------------------------- #
# Utilities                                                                   #
# --------------------------------------------------------------------------- #

def _sorted_tuple(it: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(x) for x in it))


def _as_q_per_node(
    nodes: Iterable[int],
    alphabet_sizes: Optional[Mapping[int, int]],
    default_q: int
) -> Dict[int, int]:
    if alphabet_sizes is None:
        return {int(n): int(default_q) for n in nodes}
    # copy & fill in any missing nodes with default_q
    out: Dict[int, int] = {int(k): int(v) for k, v in alphabet_sizes.items()}
    for n in nodes:
        if int(n) not in out:
            out[int(n)] = int(default_q)
    return out


# --------------------------------------------------------------------------- #
# Fixed λ_c by SplitMix64‑derived integer coefficients                        #
# --------------------------------------------------------------------------- #

MASK64 = (1 << 64) - 1

def _mix64(z: int) -> int:
    """SplitMix64 mixer (deterministic, platform‑independent)."""
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return z

def _u64_to_int(z: int) -> int:
    return z & MASK64


class FusionRule:
    """
    A *static* local rule λ_c: (tags on preds of c) -> {0, 1, ..., q_c-1}.

    Construction:
    λ_c(pred_tags) = (bias_c + Σ_i w_i * φ_i(x_i)) mod q_c,
    where the weights w_i, the bias bias_c, and the per-edge embeddings φ_i
    are derived deterministically from (seed, node id c, pred id, q_c, q_pred).

    Notes:
    - This is deterministic and time‑homogeneous (no dependence on when
      a configuration is first encountered).
    - It is generically many‑to‑one whenever the input domain exceeds q_c.
    - Predecessors are fed in *sorted by id*, which fixes a canonical order.
    """

    __slots__ = ("node", "q", "pred_ids", "w", "bias", "a_embed", "b_embed", "_sig_hex")

    def __init__(self, node: int, q: int, pred_ids: Tuple[int, ...], seed: int, pred_qs: Tuple[int, ...]):
        self.node = int(node)
        self.q = int(q)
        self.pred_ids = tuple(int(p) for p in pred_ids)

        # If a site's alphabet is trivial, λ_c is constant 0.
        if self.q <= 1:
            self.w = tuple()
            self.bias = 0
            self.a_embed = tuple()
            self.b_embed = tuple()
            self._sig_hex = hashlib.sha256(f"node={self.node}|q=1|nopreds".encode()).hexdigest()
            return

        # Derive a bias and edge coefficients using SplitMix64
        # Seed material includes: global seed, node id, q, and each pred id and its q.
        acc = _u64_to_int(seed)
        acc = _mix64(acc ^ (self.node * 0xD6E8FEB86659FD93))
        acc = _mix64(acc ^ (self.q * 0xA0761D6478BD642F))

        w_list = []
        a_list = []
        b_list = []
        sig_hasher = hashlib.sha256()
        sig_hasher.update(int(seed).to_bytes(8, "little", signed=False))
        sig_hasher.update(int(self.node).to_bytes(8, "little", signed=False))
        sig_hasher.update(int(self.q).to_bytes(4, "little", signed=False))

        # Per-edge coefficients
        for i, (pid, pq) in enumerate(zip(self.pred_ids, pred_qs)):
            # Include id and q_pred in the mixing stream
            acc = _mix64(acc ^ (int(pid) * 0x9E3779B185EBCA87))
            acc = _mix64(acc ^ (int(pq) * 0xC2B2AE3D27D4EB4F))

            # weight in [1, q-1] to ensure it has an effect mod q
            w_i = 1 + int(acc % (self.q - 1))
            w_list.append(w_i)

            # embedding φ_i(x) = (a_i * x + b_i) mod q
            # with a_i in [1, q-1] and b_i in [0, q-1]
            acc = _mix64(acc)
            a_i = 1 + int(acc % (self.q - 1))
            acc = _mix64(acc)
            b_i = int(acc % self.q)

            a_list.append(a_i)
            b_list.append(b_i)

            # provenance
            sig_hasher.update(int(pid).to_bytes(8, "little", signed=False))
            sig_hasher.update(int(pq).to_bytes(4, "little", signed=False))
            sig_hasher.update(int(w_i).to_bytes(4, "little", signed=False))
            sig_hasher.update(int(a_i).to_bytes(4, "little", signed=False))
            sig_hasher.update(int(b_i).to_bytes(4, "little", signed=False))

        # bias in [0, q-1]
        acc = _mix64(acc ^ 0x2545F4914F6CDD1D)
        self.bias = int(acc % self.q)

        sig_hasher.update(int(self.bias).to_bytes(4, "little", signed=False))
        self._sig_hex = sig_hasher.hexdigest()

        self.w = tuple(w_list)
        self.a_embed = tuple(a_list)
        self.b_embed = tuple(b_list)

    @property
    def signature(self) -> str:
        """Hex digest for this local rule (provenance)."""
        return self._sig_hex

    def fuse(self, pred_tags: Tuple[int, ...], pred_qs: Tuple[int, ...]) -> int:
        """
        Compute λ_c(pred_tags). For nodes with no predecessors, this is never called.
        """
        if self.q <= 1:
            return 0
        total = self.bias
        # Evaluate Σ_i w_i * φ_i(x_i) mod q
        # φ_i maps the predecessor tag value x_i (range 0..q_pred-1) into 0..q-1
        for i, (x_i, q_pred) in enumerate(zip(pred_tags, pred_qs)):
            x_i = int(x_i)
            q_pred = int(q_pred)
            # canonical embedding: affine map mod q using edge‑specific (a_i, b_i)
            phi = (self.a_embed[i] * (x_i % max(q_pred, 1)) + self.b_embed[i]) % self.q
            total = (total + self.w[i] * phi) % self.q
        return int(total)


# --------------------------------------------------------------------------- #
# State manager                                                                #
# --------------------------------------------------------------------------- #

class StateManager:
    """
    Manages the tag state X_t on a finite acyclic causal site and applies the
    deterministic update rule X_{t+1}(c) = λ_c( X_t(pred(c)) ).
    Each λ_c is realised by a site‑local FusionRule as above.

    Parameters
    ----------
    site:
        An object exposing either .get_predecessors(node) or .graph.predecessors(node).
    default_q:
        Default alphabet size for any node not explicitly assigned in `alphabet_sizes`.
    alphabet_sizes:
        Optional mapping node -> q_c, the per‑site alphabet size.
    seed:
        Integer seed used to derive the per‑site coefficients (provenance only).
        The update itself is deterministic.

    Notes
    -----
    • Nodes with no predecessors are *held constant* under the update (they act as sources).
      You can set their initial tags via `initial_state`.
    • Predecessor lists are always sorted (platform‑independent).
    """

    def __init__(
        self,
        site: Any,
        default_q: int = 2,
        alphabet_sizes: Optional[Mapping[int, int]] = None,
        seed: int = 0,
        initial_state: Optional[Mapping[int, int]] = None,
    ):
        # Discover node ids deterministically
        nodes: Iterable[int]
        if hasattr(site, "graph") and hasattr(site.graph, "nodes"):  # type: ignore[attr-defined]
            nodes = (int(n) for n in getattr(site, "graph").nodes)   # type: ignore[assignment]
        else:
            # Fallback: assume site itself is an iterable of nodes
            nodes = (int(n) for n in site)                           # type: ignore[assignment]

        nodes = sorted(set(nodes))
        self.nodes: Tuple[int, ...] = tuple(nodes)

        # Build deterministic predecessor lists (sorted)
        self._preds: Dict[int, Tuple[int, ...]] = {}
        for n in self.nodes:
            if hasattr(site, "get_predecessors") and callable(site.get_predecessors):  # type: ignore[attr-defined]
                pred = tuple(int(x) for x in site.get_predecessors(n))  # type: ignore[assignment]
            elif hasattr(site, "graph") and hasattr(site.graph, "predecessors"):      # type: ignore[attr-defined]
                pred = tuple(int(x) for x in site.graph.predecessors(n))             # type: ignore[assignment]
            else:
                raise TypeError("`site` must expose .get_predecessors(node) or .graph.predecessors(node).")
            self._preds[n] = _sorted_tuple(pred)

        # Per‑node alphabet sizes
        self.q: Dict[int, int] = _as_q_per_node(self.nodes, alphabet_sizes, default_q)
        for n, qn in self.q.items():
            if int(qn) <= 0:
                raise ValueError(f"Alphabet size for node {n} must be positive, got {qn}.")

        # Build per‑site fixed fusion rules and combined signature
        self._rules: Dict[int, FusionRule] = {}
        all_sig_bytes = bytearray()

        for n in self.nodes:
            qn = int(self.q[n])
            preds = self._preds[n]
            pred_qs = tuple(self.q[p] for p in preds)
            rule = FusionRule(node=n, q=qn, pred_ids=preds, seed=int(seed), pred_qs=pred_qs)
            self._rules[n] = rule

            # provenance
            all_sig_bytes.extend(int(n).to_bytes(8, "little", signed=False))
            all_sig_bytes.extend(int(qn).to_bytes(4, "little", signed=False))
            # encode predecessor ids
            all_sig_bytes.extend(len(preds).to_bytes(4, "little", signed=False))
            for pid in preds:
                all_sig_bytes.extend(int(pid).to_bytes(8, "little", signed=False))
            # include the per‑rule signature bytes
            all_sig_bytes.extend(bytes.fromhex(rule.signature))

        # Combined signature (global provenance)
        comb = hashlib.sha256()
        comb.update(all_sig_bytes)
        self._signature_hex: str = comb.hexdigest()

        # Initialise state
        N = len(self.nodes)
        self._index_of: Dict[int, int] = {n: i for i, n in enumerate(self.nodes)}
        self._state = np.zeros(N, dtype=np.int64)

        if initial_state is not None:
            for n, v in initial_state.items():
                if int(n) in self._index_of:
                    self._state[self._index_of[int(n)]] = int(v) % self.q[int(n)]

        # History: memory‑density per tick
        self._mem_density: list[float] = []
        self._tick: int = 0

    # ------------------------- derived info & helpers ---------------------- #

    @property
    def signature(self) -> str:
        """
        Hex digest combining all site‑wise coefficients; can be stored with run
        metadata to guarantee exact reproducibility of λ_c.
        """
        return self._signature_hex

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    def predecessors(self, node: int) -> Tuple[int, ...]:
        """Sorted predecessor tuple for `node`."""
        return self._preds[int(node)]

    def get_current_state(self) -> np.ndarray:
        """Return a copy of the current tags array aligned with `self.nodes`."""
        return self._state.copy()

    def get_memory_density(self) -> np.ndarray:
        """Return an array of the per‑tick memory‑density values."""
        return np.asarray(self._mem_density, dtype=float)

    # ------------------------------ core update --------------------------- #

    def _lambda_c(self, node: int, pred_tags: Tuple[int, ...]) -> int:
        """
        Local rule λ_c realised via the per‑site FusionRule.
        Nodes without predecessors are held constant (return current value).
        """
        if len(pred_tags) == 0:
            idx = self._index_of[int(node)]
            return int(self._state[idx])  # fixed source
        preds = self._preds[int(node)]
        pred_qs = tuple(self.q[p] for p in preds)
        return int(self._rules[int(node)].fuse(pred_tags, pred_qs))

    def step(self) -> None:
        """
        Advance one tick: X_{t+1}(c) = λ_c( X_t(pred(c)) ) for every node c.
        """
        prev = self._state
        next_state = prev.copy()

        for node in self.nodes:
            idx = self._index_of[node]
            preds = self._preds[node]
            pred_tags = tuple(int(prev[self._index_of[p]]) for p in preds)
            next_state[idx] = self._lambda_c(node, pred_tags)

        changed = float(np.count_nonzero(next_state != prev)) / float(len(self.nodes))
        self._mem_density.append(changed)

        self._state = next_state
        self._tick += 1

    def advance(self, steps: int) -> None:
        """Advance the system by `steps` ticks."""
        for _ in range(int(steps)):
            self.step()

    def reset(self, state: Optional[Mapping[int, int]] = None) -> None:
        """
        Reset the state to zero (or to the provided tags); does not change signatures.
        """
        self._state[...] = 0
        if state is not None:
            for n, v in state.items():
                if int(n) in self._index_of:
                    self._state[self._index_of[int(n)]] = int(v) % self.q[int(n)]
        self._mem_density.clear()
        self._tick = 0

    # --------------------------- provenance API --------------------------- #

    def get_fusion_signature(self) -> str:
        """Expose the combined λ_c provenance signature for run reproducibility."""
        return self._signature_hex
