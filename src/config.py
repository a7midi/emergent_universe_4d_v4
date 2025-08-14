# config.py
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict
from copy import deepcopy
import yaml


_DEFAULTS: Dict[str, Any] = {
    "simulation": {
        "total_ticks": 200,
        "seed": 42,
        "hide_layer_index": 0,   # observer hides this layer
        "log_interval": 50,
        "verbose": False,
    },
    "output": {
        "gzip": True,
        "schema": "v1",
    },
    "causal_site": {
        "layers": 16,
        "avg_nodes_per_layer": 8.0,
        "edge_probability": 0.35,
        "max_successors_R": 6,         # cap successor count (finite branching)
    },
    "tags": {
        "alphabet_size_q": 4,
        "fusion_mode": "table",        # "table" | "sum_mod_q" | "quadratic"
        "drift_hidden": True,
    },
    "analysis": {
        "entropy": {
            "max_deg_exact": 6,
            "samples": 4096,
        }
    },
    "visualization": {
        "enabled": False,
        "update_interval": 10,
        "save_frames": False,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except FileNotFoundError:
        print(f"[config] '{config_path}' not found; using defaults.")
        raw = {}
    except Exception as e:
        print(f"[config] error reading '{config_path}': {e!r}; using defaults.")
        raw = {}
    cfg = _deep_merge(_DEFAULTS, raw)
    return cfg


# Eagerly load the configuration once (suitable for small programs)
CONFIG: Dict[str, Any] = load_config()


def get_config() -> Dict[str, Any]:
    return CONFIG
