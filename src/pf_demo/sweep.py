# src/pf_demo/sweep.py
from __future__ import annotations

import csv
import gzip
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Any, DefaultDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

import math
import numpy as np

# ----------------------------
# Data classes
# ----------------------------

@dataclass(frozen=True)
class RunSpec:
    q: int
    R: int
    seed: int
    ticks: int
    layers: int
    chart_scale_k: Optional[int]
    out_dir: Path
    label: str

@dataclass
class RunResult:
    spec: RunSpec
    ok: bool
    returncode: int
    wall_seconds: float
    stdout_log: Path
    stderr_log: Path

@dataclass
class InvarianceResult:
    ks_period_norm_max: float
    ks_speed_norm_max: float
    ks_size_norm_max: float
    hill_alpha_mean: float
    hill_alpha_std: float
    atlas_graph_spearman: float


# ----------------------------
# Utilities
# ----------------------------

def _timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _read_jsonl_maybe_gz(path: Path) -> Iterable[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
    else:
        with path.open("rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue

def _find_summary_files(root: Path) -> List[Path]:
    candidates = []
    for ext in (".jsonl", ".jsonl.gz"):
        for p in root.rglob(f"pf_summary{ext}"):
            candidates.append(p)
    return sorted(candidates)

def _ks_distance(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov distance without SciPy."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    x = np.sort(x)
    y = np.sort(y)
    # Merge unique values
    values = np.concatenate([x, y])
    if values.size == 0:
        return float("nan")
    uniq = np.unique(values)
    # Empirical CDFs at uniq grid
    # For efficiency, use searchsorted
    cdf_x = np.searchsorted(x, uniq, side="right") / x.size
    cdf_y = np.searchsorted(y, uniq, side="right") / y.size
    return float(np.max(np.abs(cdf_x - cdf_y)))

def _pairwise_max_ks(samples: Dict[int, List[float]]) -> float:
    """Given mapping seed -> sample values, compute maximum pairwise KS."""
    seeds = list(samples.keys())
    if len(seeds) < 2:
        return float("nan")
    max_d = 0.0
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            d = _ks_distance(samples[seeds[i]], samples[seeds[j]])
            if not math.isnan(d):
                max_d = max(max_d, d)
    return float(max_d)

def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None

# ----------------------------
# Command construction
# ----------------------------

def build_command(
    spec: RunSpec,
    project_root: Path,
    python_exe: Optional[str] = None,
) -> List[str]:
    """
    Build the subprocess command to run one experiment.
    This assumes a CLI in export_data.py that accepts the following flags:
      --out, --q, --R, --seed, --ticks, --layers, [--chart-scale-k]
    If your project uses a different entrypoint, update here only.
    """
    entry = project_root / "export_data.py"
    if not entry.exists():
        # Fallback to src path
        candidate = project_root / "src" / "export_data.py"
        if candidate.exists():
            entry = candidate

    exe = python_exe or sys.executable

    cmd = [
        exe,
        str(entry),
        "--out", str(spec.out_dir),
        "--q", str(spec.q),
        "--R", str(spec.R),
        "--seed", str(spec.seed),
        "--ticks", str(spec.ticks),
        "--layers", str(spec.layers),
        "--write-summary-jsonl",
    ]
    if spec.chart_scale_k is not None:
        cmd += ["--chart-scale-k", str(spec.chart_scale_k)]
    return cmd

# ----------------------------
# Running one spec
# ----------------------------

def run_one(
    spec: RunSpec,
    project_root: Path,
    python_exe: Optional[str] = None,
    extra_env: Optional[Dict[str, str]] = None,
    resume: bool = True,
) -> RunResult:
    _ensure_dir(spec.out_dir)
    stdout_log = spec.out_dir / "stdout.log"
    stderr_log = spec.out_dir / "stderr.log"

    # Skip if sentinel exists and resume requested
    sentinel = spec.out_dir / "DONE.ok"
    if resume and sentinel.exists():
        return RunResult(spec, ok=True, returncode=0, wall_seconds=0.0, stdout_log=stdout_log, stderr_log=stderr_log)

    # Build command
    cmd = build_command(spec, project_root=project_root, python_exe=python_exe)

    # Env: ensure project root on PYTHONPATH
    env = os.environ.copy()
    pr = str(project_root)
    env["PYTHONPATH"] = pr + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env and env["PYTHONPATH"] else "")

    if extra_env:
        env.update(extra_env)

    # Launch
    t0 = datetime.utcnow().timestamp()
    with stdout_log.open("wb") as out_f, stderr_log.open("wb") as err_f:
        try:
            proc = subprocess.run(cmd, cwd=str(project_root), env=env, stdout=out_f, stderr=err_f, check=False)
            rc = proc.returncode
        except Exception as e:
            rc = -1
    t1 = datetime.utcnow().timestamp()
    ok = (rc == 0)

    # Touch sentinel if ok
    if ok:
        sentinel.touch()

    return RunResult(spec, ok=ok, returncode=rc, wall_seconds=(t1 - t0), stdout_log=stdout_log, stderr_log=stderr_log)

# ----------------------------
# Aggregation / invariance
# ----------------------------

def _collect_metric_samples(summary_files: List[Path]) -> Dict[Tuple[int,int], Dict[str, Dict[int, List[float]]]]:
    """
    Returns:
      by_group[(q,R)][metric_name][seed] -> list[float]
    """
    by_group: Dict[Tuple[int,int], Dict[str, Dict[int, List[float]]]] = {}
    # Metrics we know to look for; we will auto-collect any float fields too
    known_metrics = {"period_norm", "speed_norm", "size_norm", "hill_alpha", "atlas_graph_spearman"}

    for fpath in summary_files:
        # Infer q,R,seed from directory names if present
        # Expect path .../q{q}_R{R}_seed{seed}/pf_summary.jsonl[.gz]
        q = R = seed = None
        parts = fpath.parts
        for part in parts:
            if part.startswith("q") and "_R" in part and "_seed" in part:
                # q13_R4_seed42
                try:
                    # parse integers
                    p = part
                    # Formats that can appear inside folder names: q13_R4_seed42 or q=13_R=4_seed=42
                    p = p.replace("=", "")
                    toks = p.split("_")
                    q = int(toks[0][1:])
                    R = int(toks[1][1:])
                    seed = int(toks[2][4:])
                except Exception:
                    pass
            elif part.startswith("seed") and seed is None:
                try:
                    seed = int(part.replace("seed", "").replace("=", ""))
                except Exception:
                    pass

        for rec in _read_jsonl_maybe_gz(fpath):
            # If record has q/R/seed embedded, prefer those
            if "q" in rec:
                try: q = int(rec["q"])
                except Exception: pass
            if "R" in rec:
                try: R = int(rec["R"])
                except Exception: pass
            if "seed" in rec:
                try: seed = int(rec["seed"])
                except Exception: pass
            if q is None or R is None or seed is None:
                continue
            group_key = (q, R)
            g = by_group.setdefault(group_key, {})
            # Collect float-valued fields
            for k, v in rec.items():
                if k in ("q","R","seed","tick","t","ts","time","run_id","id"):
                    continue
                fv = _safe_float(v)
                if fv is None:
                    continue
                known_metrics.add(k)  # expand with arbitrary float fields we see
                by_seed = g.setdefault(k, {}).setdefault(seed, [])
                by_seed.append(fv)
    return by_group

def compute_invariance(summary_root: Path) -> InvarianceResult:
    files = _find_summary_files(summary_root)
    if not files:
        # No data; return NaNs
        return InvarianceResult(
            ks_period_norm_max=float("nan"),
            ks_speed_norm_max=float("nan"),
            ks_size_norm_max=float("nan"),
            hill_alpha_mean=float("nan"),
            hill_alpha_std=float("nan"),
            atlas_graph_spearman=float("nan"),
        )

    grouped = _collect_metric_samples(files)

    # Helper to get max KS for a metric across groups
    def max_ks(metric_name: str) -> float:
        vals: List[float] = []
        for group, metrics in grouped.items():
            samples = metrics.get(metric_name)
            if not samples:
                continue
            d = _pairwise_max_ks(samples)
            if not math.isnan(d):
                vals.append(d)
        return float(max(vals)) if vals else float("nan")

    ks_period = max_ks("period_norm")
    ks_speed = max_ks("speed_norm")
    ks_size = max_ks("size_norm")

    # Hill alpha: aggregate mean & std across groups (take last values per seed if timeseries)
    hill_vals: List[float] = []
    for group, metrics in grouped.items():
        samples = metrics.get("hill_alpha")
        if not samples:
            continue
        for seed, arr in samples.items():
            if arr:
                hill_vals.append(float(np.mean(arr[-max(1, min(50, len(arr))):])))  # average tail to be robust
    hill_mean = float(np.mean(hill_vals)) if hill_vals else float("nan")
    hill_std = float(np.std(hill_vals)) if hill_vals else float("nan")

    # Atlas/graph spearman: take median across all values seen
    ag_vals: List[float] = []
    for group, metrics in grouped.items():
        samples = metrics.get("atlas_graph_spearman")
        if not samples:
            continue
        for arr in samples.values():
            ag_vals.extend([float(x) for x in arr])
    ag_med = float(np.median(ag_vals)) if ag_vals else float("nan")

    return InvarianceResult(
        ks_period_norm_max=ks_period,
        ks_speed_norm_max=ks_speed,
        ks_size_norm_max=ks_size,
        hill_alpha_mean=hill_mean,
        hill_alpha_std=hill_std,
        atlas_graph_spearman=ag_med,
    )

# ----------------------------
# Public API
# ----------------------------

def run_sweep(
    q_values: Sequence[int],
    R_values: Sequence[int],
    seeds: Sequence[int],
    ticks: int,
    layers: int,
    label: Optional[str] = None,
    chart_scale_k: Optional[int] = None,
    project_root: Optional[str] = None,
    out_root: Optional[str] = None,
    python_exe: Optional[str] = None,
    max_workers: int = 4,
    resume: bool = True,
) -> Tuple[List[RunResult], Path]:
    """
    Run a sweep across (q, R, seed), writing one folder per run.

    Returns:
      (runs, sweep_dir)
    """
    if project_root is None:
        project_root = os.getcwd()
    project_root_p = Path(project_root).resolve()

    out_root_p = Path(out_root or (project_root_p / "runs" / "pf_sweeps")).resolve()
    _ensure_dir(out_root_p)

    label_str = label or "pf"
    time_str = _timestamp()
    sweep_dir = out_root_p / f"sweep_{label_str}_{time_str}"
    _ensure_dir(sweep_dir)

    # Write manifest header
    manifest_csv = sweep_dir / "pf_runs.csv"
    manifest_jsonl = sweep_dir / "pf_runs.jsonl"

    specs: List[RunSpec] = []
    for q in q_values:
        for R in R_values:
            for seed in seeds:
                run_dir_name = f"q{q}_R{R}_seed{seed}"
                out_dir = sweep_dir / run_dir_name
                spec = RunSpec(
                    q=int(q), R=int(R), seed=int(seed),
                    ticks=int(ticks), layers=int(layers),
                    chart_scale_k=int(chart_scale_k) if chart_scale_k is not None else None,
                    out_dir=out_dir,
                    label=label_str,
                )
                specs.append(spec)

    # Parallel execution
    runs: List[RunResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_to_spec = {
            ex.submit(run_one, spec, project_root_p, python_exe, None, resume): spec
            for spec in specs
        }
        for fut in as_completed(fut_to_spec):
            spec = fut_to_spec[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = RunResult(spec, ok=False, returncode=-1, wall_seconds=0.0,
                                stdout_log=spec.out_dir / "stdout.log",
                                stderr_log=spec.out_dir / "stderr.log")
            runs.append(res)
            # Append to manifests incrementally
            # JSONL
            with manifest_jsonl.open("a", encoding="utf-8") as jf:
                rec = {
                    "q": spec.q, "R": spec.R, "seed": spec.seed,
                    "ticks": spec.ticks, "layers": spec.layers,
                    "chart_scale_k": spec.chart_scale_k,
                    "out_dir": str(spec.out_dir),
                    "ok": res.ok, "returncode": res.returncode,
                    "wall_seconds": res.wall_seconds,
                    "stdout_log": str(res.stdout_log),
                    "stderr_log": str(res.stderr_log),
                }
                jf.write(json.dumps(rec) + "\n")

    # Write CSV manifest at end
    with manifest_csv.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["q","R","seed","ticks","layers","chart_scale_k","out_dir","ok","returncode","wall_seconds","stdout_log","stderr_log"])
        for r in runs:
            s = r.spec
            w.writerow([s.q, s.R, s.seed, s.ticks, s.layers, s.chart_scale_k, str(s.out_dir), int(r.ok), r.returncode, f"{r.wall_seconds:.3f}", str(r.stdout_log), str(r.stderr_log)])

    # After runs, compute invariance from any pf_summary.jsonl files found
    inv = compute_invariance(sweep_dir)
    inv_json = {
        "ks_period_norm_max": inv.ks_period_norm_max,
        "ks_speed_norm_max": inv.ks_speed_norm_max,
        "ks_size_norm_max": inv.ks_size_norm_max,
        "hill_alpha_mean": inv.hill_alpha_mean,
        "hill_alpha_std": inv.hill_alpha_std,
        "atlas_graph_spearman": inv.atlas_graph_spearman,
    }
    with (sweep_dir / "pf_invariance_summary.json").open("w", encoding="utf-8") as f:
        json.dump(inv_json, f, indent=2)

    print(f"✓ Wrote {sweep_dir/'pf_invariance_summary.json'}")

    return runs, sweep_dir
