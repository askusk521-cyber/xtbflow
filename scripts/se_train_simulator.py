"""Train the single-ended EndpointSimulator (ReactNexus S3 Nexus-Simulator).

Trained strictly on the Transition1x training split with energy-oriented
endpoints (tau = +1 -> lower-energy endpoint), Gaussian input-TS perturbation
noise (sigma_c = 0.10 Å), and ReactNexus Eq. S8 position + distance L1 loss.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from xtbflow.single_ended.data import (
    EndpointSimulatorDataset,
    T1xCSRStore,
    collate_simulator_batch,
)
from xtbflow.single_ended.sampler import count_parameters
from xtbflow.single_ended.simulator import (
    EndpointSimulator,
    SimulatorConfig,
    compute_simulator_loss,
)


def lr_schedule(step: int, total_steps: int, lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * float(step + 1) / float(max(1, warmup))
    p = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def eval_val(model: EndpointSimulator, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    totals = {"pos": 0.0, "dist": 0.0, "total": 0.0}
    n_b = 0
    # Deterministic clean evaluation over BOTH branches (tau=-1 and tau=+1)
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        mask = batch["atom_mask"]
        m_atom = mask.to(torch.float32)
        for sign, key in ((-1.0, "x_minus"), (+1.0, "x_plus")):
            tau = torch.full((mask.shape[0],), sign, device=device, dtype=torch.float32)
            pred = model(batch["z"], mask, batch["x_ts"], tau, charge=batch["charge"], multiplicity=batch["multiplicity"])
            tgt = batch[key]
            err = torch.sqrt(((pred - tgt).square().sum(dim=-1)) + 1.0e-8) * m_atom
            pos = (err.sum(dim=1) / m_atom.sum(dim=1).clamp_min(1.0)).mean()
            totals["pos"] += float(pos.item()) * 0.5
        gen = torch.Generator(device=device).manual_seed(20261210 + n_b)
        losses = compute_simulator_loss(model, batch, generator=gen)
        totals["dist"] += float(losses["dist"].item())
        totals["total"] += float(losses["total"].item())
        n_b += 1
    model.train()
    return {k: v / max(1, n_b) for k, v in totals.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train EndpointSimulator.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-train", type=int, default=None)
    args = ap.parse_args()

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sim_cfg = SimulatorConfig.from_dict(raw_cfg["model"])
    train_cfg = dict(raw_cfg["train"])
    if args.steps is not None:
        train_cfg["steps"] = int(args.steps)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    store = T1xCSRStore(args.cache)
    train_ds = EndpointSimulatorDataset(store, "train", limit=args.limit_train)
    val_ds = EndpointSimulatorDataset(store, "val")

    loader_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        drop_last=len(train_ds) >= int(train_cfg["batch_size"]),
        collate_fn=collate_simulator_batch,
        num_workers=int(train_cfg.get("num_workers", 4)),
        generator=loader_gen,
        persistent_workers=int(train_cfg.get("num_workers", 4)) > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        drop_last=False,
        collate_fn=collate_simulator_batch,
        num_workers=0,
    )

    model = EndpointSimulator(sim_cfg).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        betas=(float(train_cfg.get("beta1", 0.95)), float(train_cfg.get("beta2", 0.999))),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-6)),
    )
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 303)

    args.out.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {
        "schema": "xtbflow-single-ended-simulator-run/v1",
        "seed": args.seed,
        "model_cfg": sim_cfg.to_dict(),
        "train_cfg": train_cfg,
        "params": count_parameters(model),
        "n_train_records": len(train_ds),
        "n_val_records": len(val_ds),
        "cache_sha256": store.sha256,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "git_sha": git_sha,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_steps = int(train_cfg["steps"])
    eval_every = int(train_cfg.get("eval_every", 5000))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    ema_start = int(train_cfg.get("ema_start", 500))
    grad_clip = float(train_cfg.get("grad_clip", 2.0))
    lr_max = float(train_cfg["lr"])
    lr_min = float(train_cfg.get("min_lr", 1.0e-6))
    warmup = int(train_cfg.get("warmup_steps", 500))

    best_val_pos = float("inf")
    step = 0
    t0 = time.monotonic()
    with (args.out / "train_log.jsonl").open("w", encoding="utf-8") as log_f:
        while step < total_steps:
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                cur_lr = lr_schedule(step, total_steps, lr_max, lr_min, warmup)
                for group in opt.param_groups:
                    group["lr"] = cur_lr

                losses = compute_simulator_loss(model, batch, generator=noise_gen)
                if not torch.isfinite(losses["total"]):
                    raise SystemExit(f"Non-finite simulator loss at step {step}")

                opt.zero_grad(set_to_none=True)
                losses["total"].backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
                opt.step()

                step += 1
                with torch.no_grad():
                    if step < ema_start:
                        for pe, p in zip(ema.parameters(), model.parameters()):
                            pe.copy_(p)
                    else:
                        k_ema = step - ema_start + 1
                        decay = min(ema_decay, (1.0 + k_ema) / (10.0 + k_ema))
                        for pe, p in zip(ema.parameters(), model.parameters()):
                            pe.lerp_(p, 1.0 - decay)

                if step % 200 == 0 or step == total_steps:
                    row = {
                        "step": step,
                        "lr": cur_lr,
                        "grad_norm": gnorm,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        **{f"train_{k}": float(v.item()) for k, v in losses.items()},
                    }
                    log_f.write(json.dumps(row) + "\n")
                    log_f.flush()

                if step % eval_every == 0 or step == total_steps:
                    vl = eval_val(ema, val_loader, device)
                    log_f.write(json.dumps({"step": step, "elapsed_s": round(time.monotonic() - t0, 2), **{f"val_{k}": v for k, v in vl.items()}}) + "\n")
                    log_f.flush()
                    ckpt = {"ema": ema.state_dict(), "model": model.state_dict(), "step": step, "val_losses": vl, **meta}
                    torch.save(ckpt, args.out / f"ckpt_{step}.pt")
                    # ReactNexus S3.4: select checkpoint by lowest validation position loss!
                    if vl["pos"] < best_val_pos:
                        best_val_pos = vl["pos"]
                        torch.save(ckpt, args.out / "ckpt_best.pt")

                if step >= total_steps:
                    break

    summary = {
        "status": "COMPLETED",
        "steps": step,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "best_val_pos_angstrom": best_val_pos,
        "params": meta["params"],
        "device": meta["device"],
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
