"""Config loading, command-line overrides, and protocol hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

# Sections that never affect results; excluded from the protocol hash.
NON_PROTOCOL_SECTIONS = ("project", "runtime")

MODELS = ("efficientad", "refae")


def _set_nested(cfg: dict, dotted_key: str, value) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"Unknown config section '{k}' in override '{dotted_key}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key '{dotted_key}'")
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML config and apply `section.key=value` overrides (values parsed as YAML)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got '{item}'")
        key, raw = item.split("=", 1)
        _set_nested(cfg, key.strip(), yaml.safe_load(raw))
    _expand_env(cfg["project"])
    return cfg


def _expand_env(section: dict) -> None:
    """Expand ${VAR} in project paths (e.g. data_root: ${MVTEC_AD2_ROOT})."""
    for k, v in section.items():
        if isinstance(v, str) and "$" in v:
            expanded = os.path.expandvars(v)
            # Left unexpanded if unset; data access then fails with a clear hint.
            section[k] = expanded


def merge_run_config(run_cfg: dict, current_cfg: dict) -> dict:
    """Use a run's saved protocol settings with the current session's paths/runtime."""
    cfg = copy.deepcopy(run_cfg)
    for section in NON_PROTOCOL_SECTIONS:
        cfg[section] = copy.deepcopy(current_cfg[section])
    return cfg


def protocol_dict(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in NON_PROTOCOL_SECTIONS}


def config_hash(cfg: dict) -> str:
    blob = json.dumps(protocol_dict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def read_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
