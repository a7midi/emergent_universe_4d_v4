#!/usr/bin/env python
"""
pf_run.py — CLI wrapper for running parameter-free sweeps.

Examples:
  # Small sanity sweep
  python pf_run.py --q 13 17 --R 4 5 --seeds 42 --ticks 800 --jobs 4

  # Larger overnight sweep
  python pf_run.py --q 11 13 17 19 --R 3 4 5 --seeds 17 42 73 --ticks 12000 --layers 140 --jobs 10
"""

from __future__ import annotations
import argparse
from pathlib import Path
import os
import sys

# Allow running from source tree without installation
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    # Prefer local sweep module (drop-in replacement)
    from sweep import run_sweep  # type: ignore
except Exception:
    # Fallback: if stored under src/pf_demo/sweep.py
    sys.path.insert(0, str(_THIS_DIR / "src"))
    try:
        from pf_demo.sweep import run_sweep  # type: ignore
    except Exception as e:
        raise RuntimeError("Could not import run_sweep from sweep.py or src/pf_demo/sweep.py") from e


def positive_int(value: str) -> int:
    iv = int(value)
    if iv <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return iv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run parameter-free sweep across (q, R, seed)")
    p.add_argument("--q", type=positive_int, nargs="+", required=True, help="Hidden alphabet sizes q (one or more)")
    p.add_argument("--R", type=positive_int, nargs="+", required=True, help="Out-degree R values (one or more)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds")
    p.add_argument("--ticks", type=positive_int, default=2000, help="Ticks per run")
    p.add_argument("--layers", type=positive_int, default=64, help="Causal depth (layers) per run")
    p.add_argument("--label", type=str, default="pf", help="Label to include in sweep folder name")
    p.add_argument("--chart-scale-k", type=int, default=None, help="Scale parameter forwarded to exporters")
    p.add_argument("--out-root", type=str, default=str(_THIS_DIR / "runs" / "pf_sweeps"), help="Output root folder")
    p.add_argument("--project-root", type=str, default=str(_THIS_DIR), help="Project root (where export_data.py lives)")
    p.add_argument("--python-exe", type=str, default=sys.executable, help="Python interpreter to use for subprocesses")
    p.add_argument("--jobs", type=positive_int, default=max(1, (os.cpu_count() or 4) // 2), help="Parallel workers")
    p.add_argument("--no-resume", action="store_true", help="Do not skip runs with DONE.ok sentinel")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(args.project_root).resolve()

    print("=== Parameter-free sweep ===")
    print(f"Project root         : {project_root}")
    print(f"Output root          : {args.out_root}")
    print(f"q values             : {args.q}")
    print(f"R values             : {args.R}")
    print(f"Seeds                : {args.seeds}")
    print(f"Ticks                : {args.ticks}")
    print(f"Layers               : {args.layers}")
    print(f"Jobs                 : {args.jobs}")
    print(f"Chart scale k        : {args.chart_scale_k}")
    print(f"Python               : {args.python_exe}")
    print(f"Resume               : {not args.no_resume}")

    runs, sweep_dir = run_sweep(
        q_values=args.q,
        R_values=args.R,
        seeds=args.seeds,
        ticks=args.ticks,
        layers=args.layers,
        label=args.label,
        chart_scale_k=args.chart_scale_k,
        project_root=str(project_root),
        out_root=args.out_root,
        python_exe=args.python_exe,
        max_workers=args.jobs,
        resume=not args.no_resume,
    )

    print("\n=== Sweep complete ===")
    print(f"Results folder: {sweep_dir}")
    print(f"Total runs completed: {len(runs)}")


if __name__ == "__main__":
    main()
