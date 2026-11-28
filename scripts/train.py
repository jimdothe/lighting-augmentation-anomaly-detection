"""Train one or more runs. Re-running the same command resumes from the last checkpoint.

Examples
  python scripts/train.py --model efficientad --setting S00 --seed 11
  python scripts/train.py --model efficientad --setting S11 --seed 11 22 33
  python scripts/train.py --model refae --seed 11 22 33
  python scripts/train.py --model efficientad --setting S00 --seed 11 --tag pilot \
         --set efficientad.train_steps=1000
"""
from __future__ import annotations

from _common import base_parser, load

from lightad.train import train_efficientad, train_refae
from lightad.utils import get_device, run_dir_for


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["efficientad", "refae"], required=True)
    p.add_argument("--setting", nargs="*", default=["S00"],
                   help="EfficientAD settings (ignored for refae)")
    p.add_argument("--seed", nargs="*", type=int, default=None, help="default: config seeds")
    p.add_argument("--category", nargs="*", default=None, help="default: config categories")
    p.add_argument("--tag", default=None, help="e.g. 'pilot' -> outputs/runs_pilot (excluded from analysis)")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    cfg = load(args)
    device = get_device(args.device)
    seeds = args.seed or cfg["seeds"]
    cats = args.category or cfg["categories"]
    settings = ["REF"] if args.model == "refae" else args.setting
    for cat in cats:
        for setting in settings:
            for seed in seeds:
                rd = run_dir_for(cfg, cat, args.model, setting, seed, args.tag)
                print(f"\n##### {cat} | {args.model} | {setting} | seed {seed} -> {rd}")
                if args.model == "efficientad":
                    train_efficientad(cfg, cat, setting, seed, rd, device)
                else:
                    train_refae(cfg, cat, seed, rd, device)


if __name__ == "__main__":
    main()
