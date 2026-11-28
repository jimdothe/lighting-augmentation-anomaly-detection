"""Shared CLI plumbing for the scripts (adds src/ to the import path)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lightad.config import load_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(REPO / "configs" / "base.yaml"))
    p.add_argument("--set", nargs="*", default=[], metavar="section.key=value",
                   help="override config values, e.g. --set efficientad.train_steps=1000")
    return p


def load(args) -> dict:
    return load_config(args.config, args.set)


def iter_run_dirs(cfg: dict, tag: str | None = None):
    from lightad.utils import runs_root
    root = runs_root(cfg, tag)
    if not root.exists():
        return []
    return sorted(p for p in root.glob("*/*") if p.is_dir())
