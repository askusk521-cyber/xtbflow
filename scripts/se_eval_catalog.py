"""Sample and evaluate a trained NexusConservedFlow on Transition1x val/test splits.

Strict reactant-only inference firewall: sampling consumes ONLY reactant views
and saves raw candidate geometries + BE matrices before offline evaluation.
Produces exact M0-compatible metrics (parent-grouped hit@0.5 Å, hit@delta curve,
event recall, validity, consistency, median RMSD on hits, unique valid events,
plus geometry-only best TS RMSD).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from xtbflow.single_ended.data import (
    SingleEndedSamplerDataset,
    T1xCSRStore,
    collate_sampler_batch,
)
from xtbflow.single_ended.graph_features import ELEMENT_TO_INDEX
from xtbflow.single_ended.metrics import (
    DELTAS,
    automorphisms,
    evaluate_query_catalog,
    parent_means,
)
from xtbflow.single_ended.sampler import (
    NexusConservedFlow,
    SamplerConfig,
    decode_be_conserved,
    reactant_only_view,
    sample_single_ended,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample & evaluate NexusConservedFlow on T1x.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--batch-queries", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-candidates", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = SamplerConfig.from_dict(ckpt["model_cfg"])
    model = NexusConservedFlow(cfg).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    store = T1xCSRStore(args.cache)
    ds = SingleEndedSamplerDataset(store, args.split, symmetrize_endpoints=False)
    loader = DataLoader(ds, batch_size=args.batch_queries, shuffle=False, collate_fn=collate_sampler_batch)
    gen = torch.Generator(device=device).manual_seed(args.seed + 777)

    t0 = time.monotonic()
    q_to_cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for batch in loader:
        rv = reactant_only_view(batch)
        rv_dev = {k: v.to(device) for k, v in rv.items()}
        out = sample_single_ended(model, rv_dev, n_samples=args.n_samples, nfe=args.nfe, generator=gen)
        xs = out["x"].cpu().numpy()
        bs = out["b_raw"].cpu().numpy()
        qids = out["rv"]["index"].cpu().numpy()
        n_atoms_rep = out["rv"]["atom_mask"].sum(dim=1).cpu().numpy()
        for q in batch["index"].tolist():
            idxs = np.flatnonzero(qids == q)
            n = int(n_atoms_rep[idxs[0]])
            q_to_cands[int(q)] = (xs[idxs, :n, :], bs[idxs, :n, :n])
    sample_s = time.monotonic() - t0

    if args.save_candidates is not None:
        args.save_candidates.parent.mkdir(parents=True, exist_ok=True)
        q_list, s_list, n_list, x_list, b_list = [], [], [], [], []
        for q in sorted(q_to_cands):
            x_arr, b_arr = q_to_cands[q]
            for sid in range(len(x_arr)):
                q_list.append(q)
                s_list.append(sid)
                n_list.append(x_arr.shape[1])
                x_list.append(x_arr[sid].astype(np.float32))
                b_list.append(b_arr[sid].astype(np.float32).ravel())
        atom_off = np.r_[0, np.cumsum(n_list)]
        np.savez_compressed(
            args.save_candidates,
            query_index=np.asarray(q_list, dtype=np.int64),
            sample_id=np.asarray(s_list, dtype=np.int64),
            n_atoms=np.asarray(n_list, dtype=np.int64),
            atom_off=atom_off.astype(np.int64),
            x=np.concatenate(x_list, axis=0),
            b_raw=np.concatenate(b_list, axis=0),
        )

    # Offline catalog evaluation (exact M0 semantics)
    t_eval = time.monotonic()
    rows = []
    parent_of: dict[int, str] = {}
    for q in sorted(q_to_cands):
        rxn = store.reaction(q)
        z = rxn["z"]
        n = len(z)
        z_idx = np.array([ELEMENT_TO_INDEX[int(v)] for v in z], dtype=np.int64)
        x_arr, b_arr = q_to_cands[q]
        mats = [decode_be_conserved(b_arr[k], z_idx, n, charge=0, multiplicity=1)[0] for k in range(len(x_arr))]
        perms, cap = automorphisms(z, rxn["b_r"])
        res = evaluate_query_catalog(z, rxn["b_r"], rxn["x_r"], rxn["b_p"], rxn["x_ts"], mats, x_arr, perms)
        res.update(index=q, parent_id=rxn["parent_id"], formula=rxn["formula"], automorphism_cap_hit=cap)
        rows.append(res)
        parent_of[q] = rxn["parent_id"]
    eval_s = time.monotonic() - t_eval

    # Aggregate parent-grouped metrics matching M0 gate_result.json
    hit_by_delta = {}
    geom_hit_by_delta = {}
    for d in DELTAS:
        ds_k = str(d)
        pm = parent_means({r["index"]: float(r["hit"][ds_k]) for r in rows}, parent_of)
        hit_by_delta[ds_k] = float(np.mean(list(pm.values())))
        gm = parent_means({r["index"]: float(r["geom_only_hit"][ds_k]) for r in rows}, parent_of)
        geom_hit_by_delta[ds_k] = float(np.mean(list(gm.values())))

    pm_valid = parent_means({r["index"]: r["valid_frac"] for r in rows}, parent_of)
    pm_event = parent_means({r["index"]: float(r["hit_event"]) for r in rows}, parent_of)
    pm_uniq = parent_means({r["index"]: float(r["unique_valid_events"]) for r in rows}, parent_of)
    hit_rmsds = [r["best_rmsd"] for r in rows if r["best_rmsd"] is not None]
    geom_rmsds = [r["geom_only_best_rmsd"] for r in rows if r["geom_only_best_rmsd"] is not None]
    cons_vals = [r["consistency"] for r in rows if r["consistency"] is not None]

    summary = {
        "schema": "xtbflow-single-ended-catalog-eval/v1",
        "split": args.split,
        "ckpt": str(args.ckpt),
        "ckpt_step": int(ckpt.get("step", -1)),
        "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "cache_sha256": store.sha256,
        "model_cfg": cfg.to_dict(),
        "n_queries": len(rows),
        "n_parents": len(set(parent_of.values())),
        "n_samples_per_query": args.n_samples,
        "nfe": args.nfe,
        "seed": args.seed,
        "sample_wall_seconds": round(sample_s, 2),
        "eval_wall_seconds": round(eval_s, 2),
        "metrics": {
            "primary_hit_0.5_parent_mean": hit_by_delta["0.5"],
            "valid_frac_parent_mean": float(np.mean(list(pm_valid.values()))),
            "event_recall_parent_mean": float(np.mean(list(pm_event.values()))),
            "event_recall_query_mean": float(np.mean([float(r["hit_event"]) for r in rows])),
            "median_rmsd_on_hits": float(np.median(hit_rmsds)) if hit_rmsds else None,
            "mean_rmsd_on_hits": float(np.mean(hit_rmsds)) if hit_rmsds else None,
            "geom_only_median_best_rmsd": float(np.median(geom_rmsds)) if geom_rmsds else None,
            "consistency_mean": float(np.mean(cons_vals)) if cons_vals else None,
            "unique_valid_events_parent_mean": float(np.mean(list(pm_uniq.values()))),
            "unique_valid_events_query_mean": float(np.mean([r["unique_valid_events"] for r in rows])),
            "hit_delta_curve_parent_mean": hit_by_delta,
            "geom_only_hit_delta_curve_parent_mean": geom_hit_by_delta,
        },
        "per_parent_hit_0.5": parent_means({r["index"]: float(r["hit"]["0.5"]) for r in rows}, parent_of),
        "per_parent_valid": pm_valid,
        "per_parent_event_recall": pm_event,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out.with_suffix(".jsonl")).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
