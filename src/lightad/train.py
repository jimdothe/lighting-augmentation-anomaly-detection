"""Training loops for EfficientAD-S (S00/S10/S01/S11) and the reference autoencoder.

Both loops are resumable: a checkpoint (`last.pt`) is written every
`runtime.checkpoint_every` steps, and the full sampling schedule is drawn up
front from the seed, so a resumed run continues with exactly the same data.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from . import lighting
from .config import config_hash, save_config
from .data import get_manifest, image_to_tiles, load_cached, to_tensor
from .inference import build_model, predict_raw_map
from .models import load_teacher_weights
from .utils import (atomic_torch_save, env_info, seed_everything, sync,
                    torch_load_trusted, write_json)

TEACHER_FILE = "pretrained_teacher_small.pth"


# ---------------------------------------------------------------- assets
def teacher_weights_path(cfg: dict) -> Path:
    p = Path(cfg["project"]["assets_root"]) / "efficientad_pretrained_weights" / TEACHER_FILE
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run scripts/download_assets.py first")
    return p


def imagenette_files(cfg: dict) -> list[str]:
    root = Path(cfg["project"]["assets_root"]) / "imagenette2-320" / "train"
    files = sorted(str(p) for p in root.glob("*/*.JPEG"))
    if not files:
        raise FileNotFoundError(f"No Imagenette images under {root} - run scripts/download_assets.py")
    return files


# ---------------------------------------------------------------- schedules
def crop_schedule(n: int, seed: int, shapes: list[tuple[int, int]], tile: int) -> dict:
    rng = np.random.default_rng([seed, lighting.STREAM_SAMPLING])
    img_idx = rng.integers(0, len(shapes), n)
    hs = np.array([s[0] for s in shapes])[img_idx]
    ws = np.array([s[1] for s in shapes])[img_idx]
    ys = np.floor(rng.random(n) * (hs - tile + 1)).astype(np.int64)
    xs = np.floor(rng.random(n) * (ws - tile + 1)).astype(np.int64)
    return {"img_idx": img_idx, "y": ys, "x": xs, "rng": rng}


def efficientad_schedule(cfg: dict, seed: int, shapes, n_inet: int) -> dict:
    e, a = cfg["efficientad"], cfg["augmentation"]
    n = e["train_steps"] * e["batch_size"]
    sched = crop_schedule(n, seed, shapes, cfg["data"]["tile_size"])
    rng = sched.pop("rng")
    sched["inet_idx"] = rng.integers(0, n_inet, n)
    sched["inet_gray"] = rng.random(n) < e["imagenet_grayscale_p"]
    sched.update(lighting.draw_native_jitter(n, seed, e["native_ae_jitter"]))
    sched.update(lighting.draw_photometric(n, seed, a["low"], a["high"]))
    return sched


# ---------------------------------------------------------------- datasets
class EfficientADTrainSet(Dataset):
    def __init__(self, cfg, category, train_images, sched, use_b, use_c, inet_files):
        self.cfg, self.category = cfg, category
        self.train_images, self.s = train_images, sched
        self.use_b, self.use_c = use_b, use_c
        self.apply_p = cfg["augmentation"]["apply_p"]
        self.inet_files = inet_files
        self.tile = cfg["data"]["tile_size"]

    def __len__(self):
        return len(self.s["img_idx"])

    def _imagenet(self, i):
        t = self.tile
        img = Image.open(self.inet_files[self.s["inet_idx"][i]]).convert("RGB")
        img = img.resize((2 * t, 2 * t), Image.Resampling.BILINEAR)
        if self.s["inet_gray"][i]:
            img = img.convert("L").convert("RGB")
        off = t // 2
        return to_tensor(np.asarray(img)[off:off + t, off:off + t])

    def __getitem__(self, i):
        s, t = self.s, self.tile
        arr = load_cached(self.cfg, self.category, self.train_images[s["img_idx"][i]], mmap=True)
        y, x = int(s["y"][i]), int(s["x"][i])
        img = to_tensor(arr[y:y + t, x:x + t])
        img = lighting.apply_photometric(img, s["aug_gate"][i], s["aug_b"][i], s["aug_c"][i],
                                        self.use_b, self.use_c, self.apply_p)
        img_ae = lighting.apply_native_jitter(img, int(s["nat_choice"][i]), s["nat_factor"][i])
        return img, img_ae, self._imagenet(i)


class CropSet(Dataset):
    def __init__(self, cfg, category, train_images, sched):
        self.cfg, self.category, self.train_images, self.s = cfg, category, train_images, sched
        self.tile = cfg["data"]["tile_size"]

    def __len__(self):
        return len(self.s["img_idx"])

    def __getitem__(self, i):
        s, t = self.s, self.tile
        arr = load_cached(self.cfg, self.category, self.train_images[s["img_idx"][i]], mmap=True)
        y, x = int(s["y"][i]), int(s["x"][i])
        return to_tensor(arr[y:y + t, x:x + t])


# ---------------------------------------------------------------- statistics
@torch.no_grad()
def teacher_channel_stats(model, cfg, category, train_images, device):
    d = cfg["data"]
    out = (Path(cfg["project"]["output_root"]) / "teacher_stats" /
           f"{category}_scale{d['resize_scale']:g}_tile{d['tile_size']}_stride{d['tile_stride']}.pt")
    if out.exists():
        st = torch.load(out, map_location="cpu")
        return st["mean"], st["std"]
    print("Computing teacher channel mean/std over training tiles (no augmentation)...")
    C = model.out_channels
    s1 = torch.zeros(C, dtype=torch.float64, device=device)
    s2 = torch.zeros(C, dtype=torch.float64, device=device)
    n = 0
    bs = cfg["runtime"]["infer_batch_size"]
    for rel in train_images:
        tiles, _ = image_to_tiles(load_cached(cfg, category, rel), d["tile_size"], d["tile_stride"])
        for i in range(0, len(tiles), bs):
            f = model.teacher(tiles[i:i + bs].to(device)).double()
            s1 += f.sum(dim=(0, 2, 3))
            s2 += (f ** 2).sum(dim=(0, 2, 3))
            n += f.shape[0] * f.shape[2] * f.shape[3]
    mean = (s1 / n).float().cpu().view(1, C, 1, 1)
    std = torch.sqrt(torch.clamp(s2 / n - (s1 / n) ** 2, min=1e-12)).float().cpu().view(1, C, 1, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": mean, "std": std, "n_positions": n}, out)
    return mean, std


@torch.no_grad()
def fit_map_quantiles(model, cfg, category, val_images, device):
    d, e = cfg["data"], cfg["efficientad"]
    model.eval()
    st, ae = [], []
    for rel in val_images:
        raw = predict_raw_map(model, load_cached(cfg, category, rel), d["tile_size"],
                              d["tile_stride"], cfg["runtime"]["infer_batch_size"], device)
        st.append(raw[0].ravel())
        ae.append(raw[1].ravel())
    st, ae = np.concatenate(st), np.concatenate(ae)
    q = [e["map_q_low"], e["map_q_high"]]
    return torch.tensor(np.quantile(st, q), dtype=torch.float32), \
        torch.tensor(np.quantile(ae, q), dtype=torch.float32)


# ---------------------------------------------------------------- shared loop
def _loader(ds, start_item, bs, cfg, device):
    idx = list(range(start_item, len(ds)))
    nw = cfg["runtime"]["num_workers"]
    return DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=nw,
                      pin_memory=device.type == "cuda", persistent_workers=False,
                      prefetch_factor=4 if nw > 0 else None)


def _run_loop(*, model, cfg, run_dir, device, ds, bs, steps, lr, weight_decay,
              step_fn, lr_drop_at=None, lr_gamma=0.1):
    params = model.trainable_parameters() if hasattr(model, "trainable_parameters") else model.parameters()
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if lr_drop_at:
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(lr_drop_at * steps)), gamma=lr_gamma)
    else:
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    ckpt_path = run_dir / "last.pt"
    start, train_seconds = 0, 0.0
    if ckpt_path.exists():
        ck = torch_load_trusted(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device)
        start, train_seconds = ck["step"], ck["train_seconds"]
        print(f"Resuming from step {start}/{steps}")
    if start >= steps:
        return train_seconds

    rt = cfg["runtime"]
    log_path = run_dir / "train_log.csv"
    new_log = not log_path.exists() or start == 0
    logf = open(log_path, "w" if new_log else "a", newline="")
    writer = None
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    seg_start = t0
    running: dict[str, float] = {}
    step = start
    try:
        for batch in _loader(ds, start * bs, bs, cfg, device):
            losses = step_fn(batch)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            opt.step()
            sch.step()
            step += 1
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach())
            if step % rt["log_every"] == 0 or step == steps:
                sync(device)
                now = time.perf_counter()
                n = rt["log_every"] if step % rt["log_every"] == 0 else step % rt["log_every"]
                row = {"step": step, **{k: v / n for k, v in running.items()},
                       "lr": opt.param_groups[0]["lr"], "sec_per_step": (now - seg_start) / n}
                if not math.isfinite(row["loss"]):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                if writer is None:
                    writer = csv.DictWriter(logf, fieldnames=list(row))
                    if new_log:
                        writer.writeheader()
                writer.writerow(row)
                logf.flush()
                print(f"step {step:>6}/{steps}  loss {row['loss']:.4f}  {row['sec_per_step']*1000:.1f} ms/step")
                running, seg_start = {}, now
            if step % rt["checkpoint_every"] == 0 or step == steps:
                sync(device)
                elapsed = train_seconds + (time.perf_counter() - t0)
                atomic_torch_save({
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sch.state_dict(), "step": step, "train_seconds": elapsed,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                }, ckpt_path)
    finally:
        logf.close()
    sync(device)
    return train_seconds + (time.perf_counter() - t0)


def _finish(model, cfg, run_dir, meta, train_seconds, device, extra=None):
    steps = meta["train_steps"]
    final = {"state_dict": model.state_dict(), "config": cfg, "meta": meta}
    atomic_torch_save(final, run_dir / "model_final.pt")
    peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
    info = {**meta, "train_seconds": round(train_seconds, 1),
            "sec_per_step": train_seconds / max(steps, 1),
            "peak_train_memory_gb (last session)": round(peak, 3) if peak else None,
            "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "env": env_info(device), **(extra or {})}
    write_json(info, run_dir / "run_info.json")
    ck = run_dir / "last.pt"
    if ck.exists():
        ck.unlink()  # optimizer state is not needed once the final model is saved
    print(f"Saved {run_dir / 'model_final.pt'}  ({train_seconds/60:.1f} min training)")


def _prepare_run(cfg, category, model_name, setting, seed, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    manifest = get_manifest(cfg, category, build_cache_for=("train", "val"))
    train_images = manifest.loc[manifest["split"] == "train", "image"].tolist()
    val_images = manifest.loc[manifest["split"] == "val", "image"].tolist()
    shapes = [load_cached(cfg, category, r, mmap=True).shape[:2] for r in train_images]
    meta = {"model": model_name, "setting": setting, "seed": seed, "category": category,
            "config_hash": config_hash(cfg), "run_dir": str(run_dir)}
    return train_images, val_images, shapes, meta


# ---------------------------------------------------------------- entry points
def train_efficientad(cfg, category, setting, seed, run_dir: Path, device):
    if (run_dir / "model_final.pt").exists():
        print(f"Already finished: {run_dir}")
        return
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(cfg["runtime"]["cudnn_benchmark"])
    e = cfg["efficientad"]
    use_b, use_c = lighting.setting_flags(cfg, setting)
    train_images, val_images, shapes, meta = _prepare_run(cfg, category, "efficientad", setting, seed, run_dir)
    meta.update({"train_steps": e["train_steps"], "brightness": use_b, "contrast": use_c})

    seed_everything(seed)  # model-initialisation stream
    model = build_model("efficientad", cfg)
    load_teacher_weights(model.teacher, teacher_weights_path(cfg))
    model.to(device)
    mean, std = teacher_channel_stats(model, cfg, category, train_images, device)
    model.t_mean.copy_(mean.to(device))
    model.t_std.copy_(std.to(device))

    inet = imagenette_files(cfg)
    sched = efficientad_schedule(cfg, seed, shapes, len(inet))
    ds = EfficientADTrainSet(cfg, category, train_images, sched, use_b, use_c, inet)

    def step_fn(batch):
        img, img_ae, img_inet = (b.to(device, non_blocking=True) for b in batch)
        return model.losses(img, img_ae, img_inet, e["hard_quantile"])

    secs = _run_loop(model=model, cfg=cfg, run_dir=run_dir, device=device, ds=ds,
                     bs=e["batch_size"], steps=e["train_steps"], lr=e["lr"],
                     weight_decay=e["weight_decay"], step_fn=step_fn,
                     lr_drop_at=e["lr_decay_at"], lr_gamma=e["lr_gamma"])
    q_st, q_ae = fit_map_quantiles(model, cfg, category, val_images, device)
    model.q_st.copy_(q_st.to(device))
    model.q_ae.copy_(q_ae.to(device))
    _finish(model, cfg, run_dir, meta, secs, device,
            {"map_quantiles": {"st": q_st.tolist(), "ae": q_ae.tolist()}})


def train_refae(cfg, category, seed, run_dir: Path, device):
    if (run_dir / "model_final.pt").exists():
        print(f"Already finished: {run_dir}")
        return
    r = cfg["ref_autoencoder"]
    train_images, _, shapes, meta = _prepare_run(cfg, category, "refae", "REF", seed, run_dir)
    meta.update({"train_steps": r["train_steps"]})
    seed_everything(seed)
    model = build_model("refae", cfg).to(device)
    sched = crop_schedule(r["train_steps"] * r["batch_size"], seed, shapes, cfg["data"]["tile_size"])
    sched.pop("rng")
    ds = CropSet(cfg, category, train_images, sched)

    def step_fn(batch):
        x = batch.to(device, non_blocking=True)
        return {"loss": model.loss(x)}

    secs = _run_loop(model=model, cfg=cfg, run_dir=run_dir, device=device, ds=ds,
                     bs=r["batch_size"], steps=r["train_steps"], lr=r["lr"],
                     weight_decay=0.0, step_fn=step_fn)
    model.eval()
    _finish(model, cfg, run_dir, meta, secs, device)
