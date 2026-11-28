"""Freeze the evaluation protocol before any test-set access.

Records the protocol config hash and a SHA-256 of every finished model, so
test evaluation can verify nothing changed afterwards. Refuses to overwrite an
existing freeze unless --force is given (log the reason in docs/protocol.md).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from _common import base_parser, iter_run_dirs, load

from lightad.config import config_hash, protocol_dict, read_config
from lightad.utils import frozen_protocol_path, read_json, sha256_file, write_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--force", action="store_true")
    p.add_argument("--note", default="", help="free-text note stored with the freeze")
    args = p.parse_args()
    cfg = load(args)
    fp = frozen_protocol_path(cfg)
    if fp.exists() and not args.force:
        raise SystemExit(f"{fp} already exists (frozen {read_json(fp)['frozen_at']}). Use --force deliberately.")
    root = Path(cfg["project"]["output_root"])
    expected = config_hash(cfg)
    runs, problems = {}, []
    for rd in iter_run_dirs(cfg):
        mf = rd / "model_final.pt"
        if not mf.exists():
            problems.append(f"unfinished run: {rd.name}")
            continue
        h = config_hash(read_config(rd / "config.yaml"))
        if h != expected:
            problems.append(f"{rd.parent.name}/{rd.name}: config hash {h} != current {expected}")
        runs[str(rd.relative_to(root))] = {"sha256": sha256_file(mf), "config_hash": h}
    if problems:
        print("Problems:", *problems, sep="\n  ")
        if not args.force:
            raise SystemExit("Fix the problems above (or use --force and document why).")
    write_json({
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config_hash": expected,
        "protocol": protocol_dict(cfg),
        "note": args.note,
        "runs": runs,
    }, fp)
    print(f"Frozen {len(runs)} runs -> {fp}")


if __name__ == "__main__":
    main()
