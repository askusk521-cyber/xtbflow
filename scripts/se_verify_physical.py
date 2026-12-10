"""ReactNexus S5.1 & S6.1–S6.2 single-step physical TS/IRC verification benchmark.

Evaluates saved candidate TS proposals (for unseen test parents) with:
1. Optional ReactNexus multi-stage pre-screening (0.15 Å heavy-atom clustering,
   EndpointSimulator one_R connectivity screen, MLIP SPE 50 kcal/mol window,
   and within-family FPS).
2. Parallel physical TS optimization + Hessian frequency verification
   (strict 1st-order saddle: 1 imag mode < -50 cm^-1) + bidirectional IRC +
   endpoint optimization & graph matching (AIMNet2-rxn, AIMNet2-wB97M-D3, or
   GFN2-xTB/tblite).
3. Fixed-denominator ReactNexus Fig. 1c–1e reporting (valid-TS %, R-match %,
   productive-connection %, refinement RMSDs, Simulator vs IRC agreement, and
   exact call/wall-clock cost ledger).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from xtbflow.single_ended.data import T1xCSRStore
from xtbflow.single_ended.graph_features import perceive_connectivity_graph
from xtbflow.single_ended.metrics import canonical_change_family, summarize_physical_verification, wilson_ci
from xtbflow.single_ended.screening import geometrical_cluster_select, spe_window_and_family_fps
from xtbflow.single_ended.verifier import (
    AIMNet2Engine,
    BOHR_PER_ANGSTROM,
    GFN2Engine,
    HARTREE_TO_KCAL,
    optimize_minimum,
    verify_ts_candidate,
)

# Worker-local cached AIMNet2 calculator (loaded once per process).
_WORKER_CALC: Any = None
_WORKER_MODEL_PATH: str | None = None


def _get_engine(engine_type: str, model_path: str | None, z: np.ndarray):
    global _WORKER_CALC, _WORKER_MODEL_PATH
    if engine_type == "gfn2":
        return GFN2Engine(z, charge=0, multiplicity=1)
    if engine_type in {"aimnet2_rxn", "aimnet2_wb97m"}:
        if model_path is None:
            raise ValueError("AIMNet2 engine requires --aimnet-model")
        if _WORKER_CALC is None or _WORKER_MODEL_PATH != model_path:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            from aimnet.calculators import AIMNet2Calculator

            _WORKER_CALC = AIMNet2Calculator(model_path)
            _WORKER_MODEL_PATH = model_path
        return AIMNet2Engine(z, _WORKER_CALC, model_name=engine_type, charge=0, multiplicity=1)
    raise ValueError(f"Unknown engine_type: {engine_type}")


def _opt_parent_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    z = np.asarray(task["z"], dtype=np.int64)
    x_r = np.asarray(task["x_r"], dtype=np.float64)
    engine = _get_engine(task["engine_type"], task["model_path"], z)
    tmp = Path(tempfile.mkdtemp(prefix="se_anchor_"))
    try:
        x_opt, e_ha = optimize_minimum(engine, x_r, tmp, maxiter=120)
        if x_opt is None or e_ha is None:
            e_ha, _ = engine.energy_gradient_bohr(x_r * BOHR_PER_ANGSTROM)
            x_opt = x_r
        return {
            "parent_id": task["parent_id"],
            "e_reactant_hartree": float(e_ha),
            "gradient_calls": int(engine.calls),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _verify_candidate_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    z = np.asarray(task["z"], dtype=np.int64)
    x_init = np.asarray(task["x_init"], dtype=np.float64)
    adj_r = np.asarray(task["adj_r"], dtype=np.int8)
    engine = _get_engine(task["engine_type"], task["model_path"], z)
    tmp = Path(tempfile.mkdtemp(prefix="se_verify_"))
    try:
        verdict = verify_ts_candidate(
            engine,
            x_init,
            adj_r,
            tmp,
            e_reactant_hartree=task["e_reactant_hartree"],
            imag_cutoff_cm1=-50.0,
            ts_maxiter=int(task["ts_maxiter"]),
            irc_maxiter=int(task["irc_maxiter"]),
            end_maxiter=int(task["end_maxiter"]),
        )
        # Drop bulky raw geometries from summary JSONL if not needed to keep evidence compact.
        out = {k: v for k, v in verdict.items() if k not in {"x_ts_opt", "x_end_minus", "x_end_plus"}}
        out["parent_id"] = task["parent_id"]
        out["query_index"] = task["query_index"]
        out["sample_id"] = task["sample_id"]
        out["sim_label"] = task.get("sim_label")
        out["sim_adj_minus"] = task.get("sim_adj_minus")
        out["sim_adj_plus"] = task.get("sim_adj_plus")
        out["spe_rel_kcal"] = task.get("spe_rel_kcal")
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _spe_batch_worker(task: dict[str, Any]) -> list[float | None]:
    os.environ["OMP_NUM_THREADS"] = "1"
    z = np.asarray(task["z"], dtype=np.int64)
    engine = _get_engine(task["engine_type"], task["model_path"], z)
    out: list[float | None] = []
    for x in task["xs"]:
        try:
            out.append(engine.energy_kcal_angstrom(np.asarray(x, dtype=np.float64)))
        except Exception:
            out.append(None)
    return out


def _adj_pair_match(a1, a2, b1, b2) -> bool:
    if a1 is None or a2 is None or b1 is None or b2 is None:
        return False
    pa, pb = (np.asarray(a1) > 0).astype(np.int8), (np.asarray(a2) > 0).astype(np.int8)
    ra, rb = (np.asarray(b1) > 0).astype(np.int8), (np.asarray(b2) > 0).astype(np.int8)
    np.fill_diagonal(pa, 0); np.fill_diagonal(pb, 0)
    np.fill_diagonal(ra, 0); np.fill_diagonal(rb, 0)
    return bool(
        (np.array_equal(pa, ra) and np.array_equal(pb, rb))
        or (np.array_equal(pa, rb) and np.array_equal(pb, ra))
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-step physical TS/IRC verification benchmark.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--engine", choices=("aimnet2_rxn", "aimnet2_wb97m", "gfn2"), default="aimnet2_rxn")
    ap.add_argument("--aimnet-model", type=Path, default=None)
    ap.add_argument("--n-per-parent", type=int, default=10)
    ap.add_argument("--max-parents", type=int, default=None)
    ap.add_argument("--sim-predictions", type=Path, default=None, help="Optional precomputed simulator JSONL")
    ap.add_argument("--screen", action="store_true", help="Apply ReactNexus S6.1 Cluster+Sim+SPE+FPS screen")
    ap.add_argument("--cluster-rmsd", type=float, default=0.15)
    ap.add_argument("--max-per-cluster", type=int, default=2)
    ap.add_argument("--spe-window-kcal", type=float, default=50.0)
    ap.add_argument("--max-per-family", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ts-maxiter", type=int, default=100)
    ap.add_argument("--irc-maxiter", type=int, default=120)
    ap.add_argument("--end-maxiter", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    store = T1xCSRStore(args.cache)
    with np.load(args.candidates, allow_pickle=False) as f:
        c = {k: f[k] for k in f.files}

    # Select one representative query per distinct unseen parent in the split (exact ReactNexus S5.1:
    # distinct unseen reactants, N candidates per reactant!).
    split_id = {"val": 1, "test": 2}[args.split]
    parent_to_first_q: dict[str, int] = {}
    for q in np.flatnonzero(store.split == split_id).tolist():
        rxn = store.reaction(int(q))
        pid = rxn["parent_id"]
        if pid not in parent_to_first_q:
            parent_to_first_q[pid] = int(q)

    selected_parents = sorted(parent_to_first_q.keys())
    if args.max_parents is not None:
        selected_parents = selected_parents[: args.max_parents]

    # Optional precomputed simulator predictions indexed by (query_index, sample_id)
    sim_map: dict[tuple[int, int], dict[str, Any]] = {}
    if args.sim_predictions is not None and args.sim_predictions.exists():
        for line in args.sim_predictions.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sim_map[(int(row["query_index"]), int(row["sample_id"]))] = row

    qids = c["query_index"]
    sids = c["sample_id"]
    offs = c["atom_off"]
    xs_all = c["x"]

    # Step 1: Optimize reactant anchors per parent in parallel
    model_path_str = str(args.aimnet_model) if args.aimnet_model is not None else None
    anchor_tasks = []
    parent_meta: dict[str, dict[str, Any]] = {}
    for pid in selected_parents:
        q = parent_to_first_q[pid]
        rxn = store.reaction(q)
        adj_r = (rxn["b_r"] > 0).astype(np.int8)
        np.fill_diagonal(adj_r, 0)
        parent_meta[pid] = {"query_index": q, "rxn": rxn, "adj_r": adj_r}
        anchor_tasks.append({
            "parent_id": pid,
            "z": rxn["z"].tolist(),
            "x_r": rxn["x_r"].tolist(),
            "engine_type": args.engine,
            "model_path": model_path_str,
        })

    anchor_energies: dict[str, float] = {}
    anchor_calls = 0
    with ProcessPoolExecutor(max_workers=min(args.workers, len(anchor_tasks))) as ex:
        for res in ex.map(_opt_parent_worker, anchor_tasks):
            anchor_energies[res["parent_id"]] = res["e_reactant_hartree"]
            anchor_calls += res["gradient_calls"]

    # Step 2: Gather candidate batches per parent & optionally apply ReactNexus S6.1 screening
    verify_tasks: list[dict[str, Any]] = []
    screening_stats = {
        "total_raw_candidates": 0,
        "after_cluster": 0,
        "after_simulator_one_r": 0,
        "after_spe_and_family_fps": 0,
        "spe_eval_calls": 0,
    }

    for pid in selected_parents:
        pm = parent_meta[pid]
        q = pm["query_index"]
        rxn = pm["rxn"]
        z = rxn["z"]
        adj_r = pm["adj_r"]
        cand_rows = np.flatnonzero(qids == q)
        # Sort by sample_id and take up to n_per_parent (for screen mode we can take all available up to n_per_parent)
        order = np.argsort(sids[cand_rows])
        cand_rows = cand_rows[order][: args.n_per_parent]
        coords_list = [xs_all[offs[k]:offs[k + 1]].astype(np.float64) for k in cand_rows]
        sample_ids = [int(sids[k]) for k in cand_rows]
        screening_stats["total_raw_candidates"] += len(coords_list)

        if not args.screen:
            chosen_local = list(range(len(coords_list)))
            spe_rels = [None] * len(coords_list)
        else:
            # Stage 1: Geometrical clustering (0.15 Å heavy-atom Kabsch RMSD)
            cl = geometrical_cluster_select(
                coords_list, z, rmsd_cutoff=args.cluster_rmsd, max_per_cluster=args.max_per_cluster
            )
            cl_idx = cl["selected_indices"]
            screening_stats["after_cluster"] += len(cl_idx)

            # Stage 2: Simulator connectivity gate (if predictions provided)
            if sim_map:
                sim_elig = [False] * len(coords_list)
                fams: list[str | None] = [None] * len(coords_list)
                cpairs: list[tuple[tuple[int, int], ...]] = [()] * len(coords_list)
                for i_loc in cl_idx:
                    sm = sim_map.get((q, sample_ids[i_loc]))
                    if sm and sm.get("sim_label") == "one_R" and sm.get("sim_productive"):
                        sim_elig[i_loc] = True
                        fams[i_loc] = str(sm.get("sim_family", "UNK"))
                        cpairs[i_loc] = tuple((int(a), int(b)) for a, b in sm.get("sim_changed_pairs", []))
                # Fallback: if simulator filters everything for a parent, keep cluster reps so we never silently drop a parent
                if not any(sim_elig):
                    for i_loc in cl_idx:
                        sim_elig[i_loc] = True
                        fams[i_loc] = "FALLBACK_CLUSTER"
                screening_stats["after_simulator_one_r"] += sum(sim_elig)
            else:
                sim_elig = [i in set(cl_idx) for i in range(len(coords_list))]
                fams = ["CLUSTER_" + str(cl["cluster_ids"][i]) for i in range(len(coords_list))]
                cpairs = [()] * len(coords_list)
                screening_stats["after_simulator_one_r"] += sum(sim_elig)

            # Stage 3: Reactive MLIP SPE evaluation on eligible reps + 50 kcal/mol window + within-family FPS
            elig_indices = [i for i, ok in enumerate(sim_elig) if ok]
            spe_vals: list[float | None] = [None] * len(coords_list)
            e_sub = _spe_batch_worker({
                "z": z.tolist(),
                "xs": [coords_list[i].tolist() for i in elig_indices],
                "engine_type": args.engine,
                "model_path": model_path_str,
            })
            screening_stats["spe_eval_calls"] += len(elig_indices)
            for i_loc, ev in zip(elig_indices, e_sub):
                spe_vals[i_loc] = ev

            fps = spe_window_and_family_fps(
                coords_list,
                z,
                spe_vals,
                fams,
                cpairs,
                window_kcal=args.spe_window_kcal,
                max_per_family=args.max_per_family,
                eligible_mask=sim_elig,
            )
            chosen_local = fps["selected_indices"]
            screening_stats["after_spe_and_family_fps"] += len(chosen_local)
            e_r_kcal = anchor_energies[pid] * HARTREE_TO_KCAL
            spe_rels = [None if e is None else float(e - e_r_kcal) for e in spe_vals]

        for i_loc in chosen_local:
            sid = sample_ids[i_loc]
            sm = sim_map.get((q, sid), {})
            verify_tasks.append({
                "parent_id": pid,
                "query_index": q,
                "sample_id": sid,
                "z": z.tolist(),
                "x_init": coords_list[i_loc].tolist(),
                "adj_r": adj_r.tolist(),
                "e_reactant_hartree": anchor_energies[pid],
                "engine_type": args.engine,
                "model_path": model_path_str,
                "ts_maxiter": args.ts_maxiter,
                "irc_maxiter": args.irc_maxiter,
                "end_maxiter": args.end_maxiter,
                "sim_label": sm.get("sim_label"),
                "sim_adj_minus": sm.get("sim_adj_minus"),
                "sim_adj_plus": sm.get("sim_adj_plus"),
                "spe_rel_kcal": spe_rels[i_loc],
            })

    # Step 3: Execute TS opt + freq + bidirectional IRC in parallel
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_verify_candidate_worker, t) for t in verify_tasks]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: (r["parent_id"], r["sample_id"]))
    summary_phys = summarize_physical_verification(records)

    # Compute unique productive channels discovered per parent & lowest barrier found
    per_parent_channels: dict[str, set[str]] = {pid: set() for pid in selected_parents}
    per_parent_min_barrier: dict[str, float] = {}
    sim_irc_common = 0
    sim_irc_raw_agree = 0
    sim_irc_screened = 0
    sim_irc_screened_agree = 0
    for rec in records:
        pid = rec["parent_id"]
        if rec["status"] == "PRODUCTIVE_TS_PASS" and rec.get("adj_product") is not None:
            adj_r = parent_meta[pid]["adj_r"]
            fam = canonical_change_family(adj_r, np.asarray(rec["adj_product"], dtype=np.int8))
            per_parent_channels[pid].add(fam)
            b_k = rec.get("barrier_kcal")
            if b_k is not None and np.isfinite(b_k) and b_k > 0:
                if pid not in per_parent_min_barrier or b_k < per_parent_min_barrier[pid]:
                    per_parent_min_barrier[pid] = float(b_k)

        # ReactNexus Fig. 1e: Simulator agreement vs actual IRC endpoints on completed IRC subset
        if rec.get("irc_converged") and rec.get("sim_adj_minus") is not None and rec.get("adj_end_minus") is not None:
            sim_irc_common += 1
            agree = _adj_pair_match(
                rec["sim_adj_minus"], rec["sim_adj_plus"], rec["adj_end_minus"], rec["adj_end_plus"]
            )
            if agree:
                sim_irc_raw_agree += 1
            if rec.get("sim_label") == "one_R":
                sim_irc_screened += 1
                if agree:
                    sim_irc_screened_agree += 1

    parents_with_productive = sum(1 for s in per_parent_channels.values() if len(s) > 0)
    output = {
        "schema": "xtbflow-single-ended-physical-verification/v1",
        "engine": args.engine,
        "aimnet_model": str(args.aimnet_model) if args.aimnet_model else None,
        "split": args.split,
        "candidates_path": str(args.candidates),
        "candidates_sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
        "cache_sha256": store.sha256,
        "screen_enabled": bool(args.screen),
        "n_parents": len(selected_parents),
        "n_per_parent_raw": args.n_per_parent,
        "screening_stats": screening_stats,
        "anchor_gradient_calls": anchor_calls,
        "total_driver_wall_seconds": round(time.monotonic() - t0, 2),
        "physical_summary": summary_phys,
        "discovery_summary": {
            "parents_with_at_least_one_productive_ts": parents_with_productive,
            "parent_discovery_rate": parents_with_productive / max(1, len(selected_parents)),
            "mean_unique_productive_channels_per_parent": float(
                np.mean([len(s) for s in per_parent_channels.values()])
            ),
            "median_lowest_barrier_kcal": float(np.median(list(per_parent_min_barrier.values())))
            if per_parent_min_barrier
            else None,
        },
        "simulator_vs_irc_agreement": {
            "n_common_irc": sim_irc_common,
            "raw_agreement_count": sim_irc_raw_agree,
            "raw_agreement_rate": sim_irc_raw_agree / sim_irc_common if sim_irc_common else None,
            "raw_agreement_ci95": wilson_ci(sim_irc_raw_agree, sim_irc_common) if sim_irc_common else None,
            "screened_one_r_count": sim_irc_screened,
            "screened_agreement_count": sim_irc_screened_agree,
            "screened_agreement_rate": sim_irc_screened_agree / sim_irc_screened if sim_irc_screened else None,
            "screened_agreement_ci95": wilson_ci(sim_irc_screened_agree, sim_irc_screened)
            if sim_irc_screened
            else None,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    # Save per-candidate records cleanly (without giant adjacency arrays unless small)
    with args.out.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            compact = {
                k: v for k, v in r.items() if k not in {"adj_end_minus", "adj_end_plus", "adj_product", "sim_adj_minus", "sim_adj_plus"}
            }
            f.write(json.dumps(compact) + "\n")
    print(json.dumps({
        "physical_summary": output["physical_summary"],
        "discovery_summary": output["discovery_summary"],
        "simulator_vs_irc_agreement": output["simulator_vs_irc_agreement"],
        "screening_stats": output["screening_stats"],
    }, indent=2))


if __name__ == "__main__":
    main()
