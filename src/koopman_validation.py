#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
koopman_validation.py

A self-contained validator for a deterministic tag-fusion program that:

1) Phase-embeds the hidden-tag alphabet Ah ≅ Z_q into q-th roots of unity
   via φ(t) = exp(2π i t / q).

2) Forms per-tick amplitude vectors a_t over nodes, then estimates the
   induced Koopman peripheral spectrum by:
   - FFT of the mean amplitude over time, and
   - Histogram of nodewise per-tick phase increments r_{t,i} = a_{t+1,i} * conj(a_{t,i}).

3) Verifies that detected frequencies lie (within tolerance) in {exp(2π i k / q)}.

4) Coarse Born-rule proxy: for a simple coarse event E (default: “ball parity is even”
   on a user-specified node subset), compares the empirical frequency of E across ticks
   to a proxy Born probability computed from amplitudes.

5) Writes koopman_summary.json with key diagnostics and a PASS/MIXED/FAIL verdict.

Library API:
    validate_koopman(tags_by_tick, q, **kwargs) -> dict

CLI usage:
    python koopman_validation.py --input tags.npy --q 4
    python koopman_validation.py --input tags.csv --q 5 --ball 0,1,2,3 --peaks 5
    python koopman_validation.py --input tags.json --peaks 7 --angle-tol 0.05

Inputs:
    - tags_by_tick: array-like of shape (T, N) with integer tags in [0, q-1]
      for T ticks and N nodes. Accepted file formats via --input:
        .npy  : numpy array of shape (T, N)
        .npz  : numpy archive with an array 'tags' of shape (T, N)
        .csv  : CSV with T rows, N columns (ints)
        .json : {"tags": [[..],..], "q": <optional q>}

Outputs:
    - koopman_summary.json (or custom via --output)

Only standard library + numpy required.

Author: (you)
License: MIT
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


# ------------------------- Utilities & core math ------------------------- #

def phase_map(tags_mod_q: np.ndarray, q: int) -> np.ndarray:
    """
    Map integer tags (mod q) to q-th roots of unity: exp(2π i t / q).

    Parameters
    ----------
    tags_mod_q : np.ndarray
        Integer array of shape (...), entries will be reduced mod q.
    q : int
        Alphabet size (>= 2).

    Returns
    -------
    np.ndarray (complex)
        Complex array of same shape with unit-modulus entries.
    """
    t_mod = np.mod(tags_mod_q.astype(np.int64, copy=False), q)
    return np.exp(2j * np.pi * t_mod / float(q))


def roots_of_unity(q: int) -> np.ndarray:
    """Return the q-th roots of unity as complex numbers (k=0..q-1)."""
    k = np.arange(q, dtype=float)
    return np.exp(2j * np.pi * k / float(q))


def nearest_root_index_from_frequency(f_norm: float, q: int) -> int:
    """
    Given a normalized frequency f in [0,1), return nearest k in {0,...,q-1}
    to m/q ≈ f (ties rounded to nearest).
    """
    m = int(np.round((f_norm % 1.0) * q)) % q
    return m


def complex_to_json(z: complex) -> Dict[str, float]:
    """Represent a complex number as a JSON-friendly dict."""
    return {"re": float(np.real(z)), "im": float(np.imag(z))}


def safe_mean_angle(z: np.ndarray) -> float:
    """
    Angle (in radians) of the mean of complex unit-magnitude samples.
    If array empty or nearly zero magnitude, return 0.0.
    """
    if z.size == 0:
        return 0.0
    m = np.mean(z)
    if np.abs(m) < 1e-12:
        return 0.0
    return float(np.angle(m))


# ------------------------- Peak detection (FFT) ------------------------- #

def top_k_indices(x: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the k largest absolute values in x (1D)."""
    k = int(max(1, min(k, x.size)))
    return np.argpartition(np.abs(x), -k)[-k:]


def estimate_peaks_fft(
    time_series: np.ndarray,
    n_peaks: int = 4,
    window: bool = True,
    pad_to_pow2: bool = True,
) -> List[Tuple[float, float]]:
    """
    Estimate top spectral peaks by FFT of a complex time series.

    Parameters
    ----------
    time_series : np.ndarray shape (T,)
        Complex or real time series.
    n_peaks : int
        Number of peaks to report.
    window : bool
        If True, apply a Hann window to reduce spectral leakage.
    pad_to_pow2 : bool
        If True, zero-pad to next power of two (improves peak resolution).

    Returns
    -------
    List[(f_norm, power)]
        f_norm in [0,1) normalized frequency (cycles per tick), power >= 0.
        Only non-negative frequencies are returned (excluding DC index 0).
    """
    x = np.asarray(time_series)
    T = x.shape[0]
    if T < 3:
        return []

    # Optional window
    if window:
        w = np.hanning(T)
        x = x * w

    # Zero-pad to next power of two
    nfft = T
    if pad_to_pow2:
        nfft = 1 << (int(np.ceil(np.log2(max(1, T)))))

    X = np.fft.fft(x, n=nfft)
    freqs = np.fft.fftfreq(nfft, d=1.0)  # cycles per tick
    power = np.abs(X) ** 2

    # Keep positive frequencies (exclude DC at 0)
    pos = freqs > 0
    if not np.any(pos):
        return []

    freqs_pos = freqs[pos]
    power_pos = power[pos]

    # Select top-k by power
    idx = top_k_indices(power_pos, n_peaks)
    # Sort peaks by descending power
    idx_sorted = idx[np.argsort(power_pos[idx])[::-1]]

    peaks: List[Tuple[float, float]] = []
    for i in idx_sorted:
        f = float(freqs_pos[i] % 1.0)
        p = float(power_pos[i])
        peaks.append((f, p))
    return peaks


# ------------------------- Event & Born proxy ------------------------- #

def default_ball_indices(n_nodes: int, explicit: Optional[Sequence[int]] = None) -> np.ndarray:
    """
    Choose a default ball (subset of nodes) for the coarse event if none provided:
    - If explicit indices provided, validate and use them.
    - Otherwise, pick the first min(32, N) nodes (deterministic choice).
    """
    if explicit is not None and len(explicit) > 0:
        arr = np.array(list(dict.fromkeys(int(i) for i in explicit)))  # unique, preserve order
        arr = arr[(arr >= 0) & (arr < n_nodes)]
        if arr.size == 0:
            raise ValueError("Given --ball indices are out of range or empty after filtering.")
        return arr
    return np.arange(min(32, n_nodes), dtype=int)


def event_parity_even(tags_ball: np.ndarray) -> bool:
    """
    Coarse event E: 'ball parity is even' => sum(tags) mod 2 == 0.
    Works for any q (uses parity of integers ignoring q).
    """
    s = int(np.sum(tags_ball))
    return (s % 2) == 0


def born_proxy_parity_even(amplitudes_ball: np.ndarray) -> float:
    """
    Coarse Born proxy for the 'ball parity even' event.

    Heuristic proxy:
      Let A = ∏_{i in ball} a_i  (product of unit-modulus complex amplitudes).
      Projector onto "even parity" ≈ (1 + A)/2, so proxy probability is |(1 + A)/2|^2.
    Properties:
      - For q=2 and a_i ∈ {+1, -1}, this is exactly 1 for even parity and 0 for odd parity.
      - For general q, smoothly interpolates between 0 and 1.

    Returns
    -------
    float in [0,1]
    """
    if amplitudes_ball.size == 0:
        return 0.0
    A = np.prod(amplitudes_ball.astype(np.complex128, copy=False))
    p = np.abs(0.5 * (1.0 + A)) ** 2
    return float(np.clip(p, 0.0, 1.0))


# ------------------------- Data structures ------------------------- #

@dataclass
class SpectralPeak:
    frequency: float                  # normalized cycles/tick in [0,1)
    power: float
    eigenvalue: Dict[str, float]      # {"re": ..., "im": ...} for exp(2π i f)
    nearest_k: int
    angle_error_rad: float
    within_tolerance: bool


@dataclass
class SpectrumCheck:
    angle_tolerance_rad: float
    peaks: List[SpectralPeak] = field(default_factory=list)
    pass_fraction: float = 0.0
    status: str = "MIXED"             # "PASS" | "MIXED" | "FAIL"


@dataclass
class EventCheck:
    name: str
    ball_indices: List[int]
    empirical_frequency: float
    born_proxy_mean: float
    residual: float
    residual_tolerance: float
    status: str = "MIXED"             # "PASS" | "MIXED" | "FAIL"


@dataclass
class KoopmanSummary:
    version: str
    q: int
    n_nodes: int
    n_ticks: int
    spectrum: SpectrumCheck
    event_check: EventCheck
    overall: str
    notes: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "q": self.q,
            "n_nodes": self.n_nodes,
            "n_ticks": self.n_ticks,
            "spectrum": {
                "angle_tolerance_rad": self.spectrum.angle_tolerance_rad,
                "peaks": [asdict(p) for p in self.spectrum.peaks],
                "pass_fraction": self.spectrum.pass_fraction,
                "status": self.spectrum.status,
            },
            "event_check": asdict(self.event_check),
            "overall": self.overall,
            "notes": list(self.notes),
        }


# ------------------------- Core validator ------------------------- #

def compare_peaks_to_roots(
    peaks: List[Tuple[float, float]],
    q: int,
    angle_tolerance_rad: float,
) -> SpectrumCheck:
    """
    Compare detected FFT peaks to the set {exp(2π i k / q)}.

    Parameters
    ----------
    peaks : List[(f_norm, power)]
        Frequencies in [0,1) and associated powers.
    q : int
        Alphabet size.
    angle_tolerance_rad : float
        Angular tolerance in radians for proximity test.

    Returns
    -------
    SpectrumCheck
    """
    result_peaks: List[SpectralPeak] = []
    if q < 2:
        return SpectrumCheck(angle_tolerance_rad=angle_tolerance_rad, peaks=result_peaks,
                             pass_fraction=0.0, status="FAIL")

    for f_norm, power in peaks:
        lam = np.exp(2j * np.pi * f_norm)
        k_near = nearest_root_index_from_frequency(f_norm, q)
        lam_ref = np.exp(2j * np.pi * (k_near / float(q)))

        # Angular error |arg(lam) - arg(lam_ref)| modulo 2π
        angle_err = np.angle(lam * np.conjugate(lam_ref))
        angle_err = float(np.abs(angle_err))  # principal value ∈ [0, π]
        ok = angle_err <= angle_tolerance_rad

        sp = SpectralPeak(
            frequency=float(f_norm),
            power=float(power),
            eigenvalue=complex_to_json(lam),
            nearest_k=int(k_near),
            angle_error_rad=angle_err,
            within_tolerance=bool(ok),
        )
        result_peaks.append(sp)

    pass_fraction = float(np.mean([p.within_tolerance for p in result_peaks])) if result_peaks else 0.0
    if pass_fraction == 1.0:
        status = "PASS"
    elif pass_fraction >= 0.5:
        status = "MIXED"
    else:
        status = "FAIL"

    return SpectrumCheck(
        angle_tolerance_rad=angle_tolerance_rad,
        peaks=result_peaks,
        pass_fraction=pass_fraction,
        status=status,
    )


def event_and_born_proxy_check(
    tags_by_tick: np.ndarray,
    amplitudes_by_tick: np.ndarray,
    ball_idx: np.ndarray,
    residual_tolerance: float,
) -> EventCheck:
    """
    Compute empirical frequency of the coarse event E ('ball parity even')
    and the mean Born-proxy probability based on amplitudes, with residual.

    Returns
    -------
    EventCheck
    """
    T, N = tags_by_tick.shape
    if ball_idx.size == 0:
        raise ValueError("Ball (subset) of nodes for the coarse event is empty.")
    if np.any(ball_idx >= N) or np.any(ball_idx < 0):
        raise ValueError("Ball indices out of range for the provided tags array.")

    empirical_bools: List[bool] = []
    born_probs: List[float] = []

    for t in range(T):
        tags_ball = tags_by_tick[t, ball_idx]
        amps_ball = amplitudes_by_tick[t, ball_idx]
        empirical_bools.append(event_parity_even(tags_ball))
        born_probs.append(born_proxy_parity_even(amps_ball))

    emp_freq = float(np.mean(empirical_bools)) if T > 0 else 0.0
    born_mean = float(np.mean(born_probs)) if T > 0 else 0.0
    residual = float(abs(emp_freq - born_mean))

    if residual <= residual_tolerance:
        status = "PASS"
    elif residual <= 2.0 * residual_tolerance:
        status = "MIXED"
    else:
        status = "FAIL"

    return EventCheck(
        name="ball_parity_even",
        ball_indices=[int(i) for i in ball_idx.tolist()],
        empirical_frequency=emp_freq,
        born_proxy_mean=born_mean,
        residual=residual,
        residual_tolerance=float(residual_tolerance),
        status=status,
    )


def validate_koopman(
    tags_by_tick: np.ndarray,
    q: int,
    peaks: int = 6,
    angle_tolerance_rad: float = 0.05,
    residual_tolerance: float = 0.1,
    ball_indices: Optional[Sequence[int]] = None,
) -> KoopmanSummary:
    """
    Run Koopman-spectrum and coarse Born-rule validations.

    Parameters
    ----------
    tags_by_tick : np.ndarray shape (T, N)
        Integer tags per tick and node.
    q : int
        Alphabet size |Ah|.
    peaks : int
        Number of FFT peaks to report.
    angle_tolerance_rad : float
        Angular tolerance for spectral proximity to {exp(2π i k / q)}.
    residual_tolerance : float
        Allowed absolute difference between empirical E frequency and mean
        Born-proxy probability (PASS threshold).
    ball_indices : Optional[Sequence[int]]
        Optional subset of nodes for the coarse event E; defaults to first 32 or all.

    Returns
    -------
    KoopmanSummary
    """
    notes: List[str] = []
    if q < 2:
        raise ValueError("Alphabet size q must be >= 2.")

    tags = np.asarray(tags_by_tick)
    if tags.ndim != 2:
        raise ValueError("tags_by_tick must be a 2D array of shape (T, N).")
    T, N = tags.shape

    # Reduce tags modulo q and warn if any out-of-range values observed
    tags_mod_q = np.mod(tags, q)
    if not np.array_equal(tags_mod_q, tags):
        notes.append("Some tag values were outside [0, q-1] and were reduced mod q.")

    # Phase embedding: a_t = exp(2π i tag / q)
    amps = phase_map(tags_mod_q, q)

    # -------- Peripheral spectrum estimation --------
    # 1) FFT on mean amplitude over nodes
    mean_amp_t = np.mean(amps, axis=1) if T > 0 else np.array([], dtype=np.complex128)
    fft_peaks = estimate_peaks_fft(mean_amp_t, n_peaks=max(1, int(peaks)))

    # 2) Nodewise per-tick increments r_{t,i} = a_{t+1,i} * conj(a_{t,i}) ∈ q-th roots
    #    Histogram gives a simple “exact” peripheral content snapshot
    if T >= 2:
        r = amps[1:, :] * np.conjugate(amps[:-1, :])
        # Snap to nearest q-th root to mitigate tiny numerical deviations
        roots = roots_of_unity(q)
        # For each r_{t,i}, nearest root index:
        # arg(r)/(2π) * q, rounded to nearest integer
        angles = np.angle(r)
        k_est = np.mod(np.round((angles / (2 * np.pi)) * q), q).astype(int)
        counts = np.bincount(k_est.flatten(), minlength=q)
        # Add a note with the dominant increment modes (by count)
        dom = np.argsort(counts)[::-1][:min(5, q)]
        dom_list = [(int(k), int(counts[k])) for k in dom if counts[k] > 0]
        notes.append(f"Dominant per-tick increment modes (k, count): {dom_list}")

    spec_check = compare_peaks_to_roots(fft_peaks, q=q, angle_tolerance_rad=angle_tolerance_rad)

    # -------- Coarse Born-rule proxy for event E --------
    ball_idx = default_ball_indices(N, explicit=ball_indices)
    event_check = event_and_born_proxy_check(tags_mod_q, amps, ball_idx, residual_tolerance)

    # -------- Verdict aggregation --------
    statuses = [spec_check.status, event_check.status]
    if all(s == "PASS" for s in statuses):
        overall = "PASS"
    elif any(s == "FAIL" for s in statuses) and not any(s == "PASS" for s in statuses):
        overall = "FAIL"
    else:
        overall = "MIXED"

    return KoopmanSummary(
        version="1.0.0",
        q=int(q),
        n_nodes=int(N),
        n_ticks=int(T),
        spectrum=spec_check,
        event_check=event_check,
        overall=overall,
        notes=notes,
    )


# ------------------------- I/O helpers & CLI ------------------------- #

def load_tags_any(path: Union[str, Path]) -> Tuple[np.ndarray, Optional[int]]:
    """
    Load tags (T x N) and optionally q from .npy, .npz['tags'], .csv, or .json.
    Returns (tags, q_maybe).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        return np.asarray(arr), None

    if p.suffix.lower() == ".npz":
        data = np.load(p, allow_pickle=False)
        if "tags" not in data:
            raise KeyError("Expected array 'tags' in .npz file.")
        return np.asarray(data["tags"]), None

    if p.suffix.lower() == ".csv":
        arr = np.loadtxt(p, delimiter=",", dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(arr), None

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if "tags" not in obj:
            raise KeyError("JSON must contain key 'tags' as a 2D array.")
        arr = np.asarray(obj["tags"], dtype=np.int64)
        q_in = int(obj["q"]) if "q" in obj and obj["q"] is not None else None
        return arr, q_in

    raise ValueError(f"Unsupported input file extension: {p.suffix}")


def parse_ball_indices(arg: Optional[str]) -> Optional[List[int]]:
    """
    Parse --ball argument: comma-separated list of integers, e.g. "0,1,2".
    Returns None if arg is None or empty string.
    """
    if arg is None or str(arg).strip() == "":
        return None
    parts = [s.strip() for s in str(arg).split(",") if s.strip() != ""]
    out: List[int] = []
    for s in parts:
        try:
            out.append(int(s))
        except Exception as e:
            raise ValueError(f"Invalid node index '{s}' in --ball.") from e
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Koopman validation: peripheral spectrum check + coarse Born-rule proxy."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to tags file (.npy/.npz/.csv/.json)")
    parser.add_argument("--q", type=int, default=None, help="Alphabet size q (overrides value in JSON).")
    parser.add_argument("--peaks", type=int, default=6, help="Number of FFT peaks to report (default 6).")
    parser.add_argument("--angle-tol", type=float, default=0.05, help="Angular tolerance (radians) for spectral check.")
    parser.add_argument("--resid-tol", type=float, default=0.1, help="Tolerance for Born-proxy residual (default 0.1).")
    parser.add_argument("--ball", type=str, default=None, help="Comma-separated node indices for the coarse event ball.")
    parser.add_argument("--output", type=str, default="koopman_summary.json", help="Output JSON path.")
    args = parser.parse_args(argv)

    tags, q_in = load_tags_any(args.input)
    q = args.q if args.q is not None else q_in
    if q is None:
        raise ValueError("Alphabet size q not provided: pass --q or include 'q' in the JSON input.")

    ball = parse_ball_indices(args.ball)

    summary = validate_koopman(
        tags_by_tick=tags,
        q=int(q),
        peaks=int(args.peaks),
        angle_tolerance_rad=float(args.angle_tol),
        residual_tolerance=float(args.resid_tol),
        ball_indices=ball,
    )

    out_path = Path(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary.to_json(), f, indent=2)

    print(f"Wrote {out_path} with overall status: {summary.overall}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
