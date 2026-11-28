"""Config loading, command-line overrides, and protocol hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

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
    _resolve_project(cfg["project"])
    return cfg


_VAR = re.compile(r"\$\{(\w+)(?::-([^${}]*))?\}")


def _expand(value: str, env: dict) -> str:
    """Expand ${VAR} and ${VAR:-default} (defaults may nest), innermost first.

    Unset variables without a default are left as-is, so data access later fails
    with a clear hint instead of silently using a wrong path.
    """
    while True:
        new = _VAR.sub(lambda m: env.get(m.group(1)) or (m.group(2) if m.group(2) is not None else m.group(0)),
                       value)
        if new == value:
            return value
        value = new


def _dotenv() -> dict:
    """KEY=value lines from <repo>/.env, if present (optional, git-ignored)."""
    path, out = REPO_ROOT / ".env", {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


def _resolve_project(section: dict) -> None:
    """Resolve project paths: environment variables, ${workdir}, repo-relative paths.

    `workdir` is the single folder holding data, cache, assets and outputs
    (default: <repo>/workspace, or $LIGHTAD_WORKDIR). The other paths default to
    sub-folders of it, so overriding `project.workdir` moves everything at once.
    Relative paths are taken relative to the repository root.
    """
    def finish(v: str) -> str:
        if "${" in v:
            return v
        p = Path(v).expanduser()
        return str(p if p.is_absolute() else (REPO_ROOT / p).resolve())

    env = {**_dotenv(), **os.environ}  # real environment wins over .env
    if isinstance(section.get("workdir"), str):
        section["workdir"] = finish(_expand(section["workdir"], env))
        env["workdir"] = section["workdir"]
    for k, v in section.items():
        if k != "workdir" and isinstance(v, str):
            section[k] = finish(_expand(v, env))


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
