"""Run trained EndpointSimulator over saved Sampler candidate TS archives.

Outputs a JSONL with predicted endpoints, ``one_R / both_R / no_R`` classification,
canonical mapped bond-change family, and whether the Simulator-inferred product
matches the Sampler's decoded conserved BE event.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from xtbflow.single_ended.data import T1xCSRStore
from xtbflow.single_ended.metrics import automorphisms, canonical_change_family
from xtbflow.single_ended.simulator import (
    EndpointSimulator,
    SimulatorConfig,
    classify_endpoint_connection,
    predict_endpoints_batch,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run EndpointSimulator over candidate TS archive.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--sim-ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--n-per-parent", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.sim_ckpt, map_location=device, weights_only=False)
    sim = EndpointSimulator(SimulatorConfig.from_dict(ckpt["model_cfg"])).to(device)
    sim.load_state_dict(ckpt["ema"])
    sim.eval()

    store = T1xCSRStore(args.cache)
    with np.load(args.candidates, allow_pickle=False) as f:
        c = {k: f[k] for k in f.files}

    split_id = {"val": 1, "test": 2}[args.split]
    parent_to_q: dict[str, int] = {}
    for q in np.flatnonzero(store.split == split_id).tolist():
        rxn = store.reaction(int(q))
        if rxn["parent_id"] not in parent_to_q:
            parent_to_q[rxn["parent_id"]] = int(q)

    qids = c["query_index"]
    sids = c["sample_id"]
    offs = c["atom_off"]
    xs_all = c["x"]

    z_list, x_list, meta_list = [], [], []
    perms_cache: dict[str, np.ndarray] = {}
    adj_r_cache: dict[str, np.ndarray] = {}
    for pid in sorted(parent_to_q):
        q = parent_to_q[pid]
        rxn = store.reaction(q)
        adj_r = (rxn["b_r"] > 0).astype(np.int8)
        np.fill_diagonal(adj_r, 0)
        adj_r_cache[pid] = adj_r
        perms, _ = automorphisms(rxn["z"], rxn["b_r"])
        perms_cache[pid] = perms

        rows = np.flatnonzero(qids == q)
        order = np.argsort(sids[rows])
        rows = rows[order][: args.n_per_parent]
        for k in rows:
            z_list.append(rxn["z"])
            x_list.append(xs_all[offs[k]:offs[k + 1]].astype(np.float32))
            meta_list.append((pid, q, int(sids[k])))

    preds = predict_endpoints_batch(sim, z_list, x_list, batch_size=128, device=device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"one_R": 0, "both_R": 0, "no_R": 0}
    with args.out.open("w", encoding="utf-8") as f:
        for (pid, q, sid), pred in zip(meta_list, preds):
            adj_r = adj_r_cache[pid]
            conn = classify_endpoint_connection(adj_r, pred["adj_minus"], pred["adj_plus"])
            counts[conn["label"]] = counts.get(conn["label"], 0) + 1
            fam = (
                canonical_change_family(adj_r, conn["adj_product"], perms_cache[pid])
                if conn["adj_product"] is not None
                else None
            )
            row = {
                "parent_id": pid,
                "query_index": q,
                "sample_id": sid,
                "sim_label": conn["label"],
                "sim_productive": bool(conn["productive"]),
                "sim_family": fam,
                "sim_changed_pairs": [list(p) for p in conn["changed_pairs"]],
                "sim_adj_minus": pred["adj_minus"].tolist(),
                "sim_adj_plus": pred["adj_plus"].tolist(),
            }
            f.write(json.dumps(row) + "\n")

    print(json.dumps({"total": len(meta_list), "counts": counts, "wall_s": round(time.monotonic() - t0, 2)}, indent=2))


if __name__ == "__main__":
    main()
