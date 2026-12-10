"""Evaluate trained EndpointSimulator on T1x test split (ReactNexus S5.2).

Evaluates:
1. Clean DFT reference TSs (endpoint-graph recovery, heavy/all-atom endpoint RMSD).
2. Perturbed TS robustness sweep (sigma = 0.05, 0.10, 0.20 Å).
3. Optional comparison on Sampler-generated TSs against actual IRC verification JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from xtbflow.single_ended.data import EndpointSimulatorDataset, T1xCSRStore
from xtbflow.single_ended.graph_features import perceive_connectivity_graph
from xtbflow.single_ended.metrics import wilson_ci
from xtbflow.single_ended.screening import kabsch_rmsd_subset
from xtbflow.single_ended.simulator import (
    EndpointSimulator,
    SimulatorConfig,
    classify_endpoint_connection,
    predict_endpoints_batch,
)


def _adj_pair_matches(pred_a: np.ndarray, pred_b: np.ndarray, ref_a: np.ndarray, ref_b: np.ndarray) -> bool:
    pa = (pred_a > 0).astype(np.int8)
    pb = (pred_b > 0).astype(np.int8)
    ra = (ref_a > 0).astype(np.int8)
    rb = (ref_b > 0).astype(np.int8)
    np.fill_diagonal(pa, 0); np.fill_diagonal(pb, 0)
    np.fill_diagonal(ra, 0); np.fill_diagonal(rb, 0)
    return bool(
        (np.array_equal(pa, ra) and np.array_equal(pb, rb))
        or (np.array_equal(pa, rb) and np.array_equal(pb, ra))
    )


def eval_at_sigma(
    model: EndpointSimulator,
    ds: EndpointSimulatorDataset,
    sigma: float,
    device: str,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    z_list, x_in_list = [], []
    for rec in ds.records:
        x = rec["x_ts"].copy()
        if sigma > 0.0:
            noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
            noise -= noise.mean(axis=0, keepdims=True)
            x = x + noise
        z_list.append(rec["z"])
        x_in_list.append(x)

    preds = predict_endpoints_batch(model, z_list, x_in_list, device=device)
    n = len(ds.records)
    both_match = 0
    one_r_pass = 0
    one_r_and_match = 0
    heavy_rmsds: list[float] = []
    all_rmsds: list[float] = []

    for rec, pred in zip(ds.records, preds):
        z = rec["z"]
        heavy = np.flatnonzero(z > 1)
        ref_minus_adj = perceive_connectivity_graph(z, rec["x_minus"])
        ref_plus_adj = perceive_connectivity_graph(z, rec["x_plus"])
        adj_r = ref_plus_adj if rec["reactant_is_plus"] else ref_minus_adj

        ok_both = _adj_pair_matches(pred["adj_minus"], pred["adj_plus"], ref_minus_adj, ref_plus_adj)
        if ok_both:
            both_match += 1

        conn = classify_endpoint_connection(adj_r, pred["adj_minus"], pred["adj_plus"])
        if conn["label"] == "one_R" and conn["productive"]:
            one_r_pass += 1
            if ok_both:
                one_r_and_match += 1

        # Match predicted endpoints to reference endpoints by best alignment pairing (either orientation)
        d_same = 0.5 * (
            kabsch_rmsd_subset(pred["x_minus"], rec["x_minus"], heavy)
            + kabsch_rmsd_subset(pred["x_plus"], rec["x_plus"], heavy)
        )
        d_swap = 0.5 * (
            kabsch_rmsd_subset(pred["x_minus"], rec["x_plus"], heavy)
            + kabsch_rmsd_subset(pred["x_plus"], rec["x_minus"], heavy)
        )
        if d_same <= d_swap:
            pairs = ((pred["x_minus"], rec["x_minus"]), (pred["x_plus"], rec["x_plus"]))
        else:
            pairs = ((pred["x_minus"], rec["x_plus"]), (pred["x_plus"], rec["x_minus"]))
        for xp, xr in pairs:
            heavy_rmsds.append(kabsch_rmsd_subset(xp, xr, heavy))
            all_rmsds.append(kabsch_rmsd_subset(xp, xr))

    return {
        "sigma_angstrom": sigma,
        "n_reactions": n,
        "raw_both_endpoint_graph_match": both_match / n if n else 0.0,
        "raw_both_match_count": both_match,
        "raw_ci95": wilson_ci(both_match, n),
        "screened_one_r_count": one_r_pass,
        "screened_both_match_rate": one_r_and_match / one_r_pass if one_r_pass else 0.0,
        "pooled_endpoint_heavy_rmsd_mean": float(np.mean(heavy_rmsds)),
        "pooled_endpoint_heavy_rmsd_median": float(np.median(heavy_rmsds)),
        "pooled_endpoint_all_rmsd_mean": float(np.mean(all_rmsds)),
        "pooled_endpoint_all_rmsd_median": float(np.median(all_rmsds)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate EndpointSimulator on T1x test split.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20])
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = EndpointSimulator(SimulatorConfig.from_dict(ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    store = T1xCSRStore(args.cache)
    ds = EndpointSimulatorDataset(store, args.split)
    t0 = time.monotonic()
    sweep = [eval_at_sigma(model, ds, float(s), device, args.seed + int(round(s * 1000))) for s in args.sigmas]
    result = {
        "schema": "xtbflow-single-ended-simulator-eval/v1",
        "split": args.split,
        "ckpt": str(args.ckpt),
        "ckpt_step": int(ckpt.get("step", -1)),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "cache_sha256": store.sha256,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "results_by_sigma": sweep,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(sweep, indent=2))


if __name__ == "__main__":
    main()
