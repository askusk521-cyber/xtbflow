"""Run multi-step kinetic-guided reaction network discovery (ReactNexus S6.5).

Uses:
1. Trained graph-only ``NexusConservedFlow`` (no 3D reactant needed for newly
   discovered intermediates!) to propose TS candidates directly from each
   expanded molecular state's connectivity graph.
2. Trained ``EndpointSimulator`` to screen ``one_R`` productive proposals.
3. Multi-stage geometrical clustering + MLIP SPE window + within-family FPS.
4. Parallel AIMNet2 TS optimization + Hessian frequency check + bidirectional
   IRC + endpoint optimization.
5. Persistent global priority pool ranked by ReactNexus Eq. S11 route barrier
   score S(v) with branching factor ``n`` across ``max_rounds`` expansion rounds.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from xtbflow.single_ended.data import T1xCSRStore
from xtbflow.single_ended.explorer import (
    NetworkEdge,
    NetworkNode,
    ReactionNetworkGraph,
    canonical_state_id,
)
from xtbflow.single_ended.graph_features import (
    ELEMENT_TO_INDEX,
    MAX_GRAPH_DIST,
    VALENCE_ELECTRONS,
    compute_atom_topo_features,
    perceive_connectivity_graph,
    shortest_path_distances,
)
from xtbflow.single_ended.metrics import canonical_change_family
from xtbflow.single_ended.sampler import NexusConservedFlow, SamplerConfig, sample_single_ended
from xtbflow.single_ended.screening import geometrical_cluster_select, spe_window_and_family_fps
from xtbflow.single_ended.simulator import (
    EndpointSimulator,
    SimulatorConfig,
    classify_endpoint_connection,
    predict_endpoints_batch,
)
from xtbflow.single_ended.verifier import (
    AIMNet2Engine,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL,
    optimize_minimum,
    verify_ts_candidate,
)

_CALC_CACHE: Any = None
_CALC_PATH: str | None = None


def _get_aimnet(model_path: str, z: np.ndarray) -> AIMNet2Engine:
    global _CALC_CACHE, _CALC_PATH
    os.environ["OMP_NUM_THREADS"] = "1"
    if _CALC_CACHE is None or _CALC_PATH != model_path:
        from aimnet.calculators import AIMNet2Calculator

        _CALC_CACHE = AIMNet2Calculator(model_path)
        _CALC_PATH = model_path
    return AIMNet2Engine(z, _CALC_CACHE, model_name="aimnet2_rxn", charge=0, multiplicity=1)


def _infer_be_from_geometry(z: np.ndarray, x: np.ndarray, adj_fallback: np.ndarray) -> np.ndarray:
    """Infer integer BE matrix from 3D geometry via RDKit DetermineBonds, falling back to single-bond adj."""
    n = len(z)
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
        from xtbflow.single_ended.graph_features import ATOMIC_NUM_TO_SYMBOL

        lines = [str(n), ""] + [
            f"{ATOMIC_NUM_TO_SYMBOL[int(a)]} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for a, p in zip(z, x)
        ]
        mol = Chem.MolFromXYZBlock("\n".join(lines) + "\n")
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        b = np.zeros((n, n), dtype=np.int64)
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            b[i, j] = b[j, i] = int(round(bond.GetBondTypeAsDouble()))
        bsum = b.sum(axis=1)
        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            lone = VALENCE_ELECTRONS[atom.GetAtomicNum()] - atom.GetFormalCharge() - int(bsum[i])
            if lone < 0 or lone % 2:
                raise ValueError("invalid lone pair")
            b[i, i] = lone
        return b
    except Exception:
        b = (np.asarray(adj_fallback) > 0).astype(np.int64)
        np.fill_diagonal(b, 0)
        for i in range(n):
            lone = max(0, VALENCE_ELECTRONS.get(int(z[i]), 4) - int(b[i].sum()))
            b[i, i] = lone - (lone % 2)
        return b


def _verify_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    z = np.asarray(task["z"], dtype=np.int64)
    x_init = np.asarray(task["x_init"], dtype=np.float64)
    adj_r = np.asarray(task["adj_r"], dtype=np.int8)
    engine = _get_aimnet(task["model_path"], z)
    tmp = Path(tempfile.mkdtemp(prefix="se_net_"))
    try:
        verdict = verify_ts_candidate(
            engine,
            x_init,
            adj_r,
            tmp,
            e_reactant_hartree=task["e_reactant_hartree"],
            imag_cutoff_cm1=-50.0,
            ts_maxiter=100,
            irc_maxiter=120,
            end_maxiter=60,
        )
        # If productive, compute product minimum energy & geometry cleanly.
        x_prod = None
        e_prod_ha = None
        if verdict["status"] == "PRODUCTIVE_TS_PASS":
            adj_m = np.asarray(verdict["adj_end_minus"], dtype=np.int8)
            adj_p = np.asarray(verdict["adj_end_plus"], dtype=np.int8)
            if np.array_equal((adj_m > 0), (adj_r > 0)):
                x_prod = np.asarray(verdict["x_end_plus"], dtype=np.float64)
            else:
                x_prod = np.asarray(verdict["x_end_minus"], dtype=np.float64)
            e_prod_ha, _ = engine.energy_gradient_bohr(x_prod * BOHR_PER_ANGSTROM)
        verdict["x_prod_opt"] = x_prod.tolist() if x_prod is not None else None
        verdict["e_prod_hartree"] = float(e_prod_ha) if e_prod_ha is not None else None
        verdict["cand_idx"] = task["cand_idx"]
        return verdict
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _build_reactant_view(z: np.ndarray, b_r: np.ndarray, x_r: np.ndarray | None, device: torch.device) -> dict[str, torch.Tensor]:
    n = len(z)
    adj = (b_r > 0).astype(np.int64)
    np.fill_diagonal(adj, 0)
    spd = shortest_path_distances(adj, max_dist=MAX_GRAPH_DIST)
    topo = compute_atom_topo_features(z, b_r, charge=0, multiplicity=1)
    x_use = np.zeros((n, 3), dtype=np.float32) if x_r is None else (x_r - x_r.mean(axis=0, keepdims=True)).astype(np.float32)
    return {
        "z": torch.tensor([[ELEMENT_TO_INDEX[int(v)] for v in z]], dtype=torch.long, device=device),
        "atom_mask": torch.ones((1, n), dtype=torch.bool, device=device),
        "x_r": torch.from_numpy(x_use)[None].to(device),
        "b_r": torch.from_numpy(b_r.astype(np.float32))[None].to(device),
        "atom_topo": torch.from_numpy(topo)[None].to(device),
        "spd": torch.from_numpy(spd)[None].to(device),
        "charge": torch.zeros(1, dtype=torch.float32, device=device),
        "multiplicity": torch.ones(1, dtype=torch.float32, device=device),
        "index": torch.zeros(1, dtype=torch.long, device=device),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multi-step kinetic-guided reaction network discovery.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--sampler-ckpt", type=Path, required=True)
    ap.add_argument("--simulator-ckpt", type=Path, required=True)
    ap.add_argument("--aimnet-model", type=Path, required=True)
    ap.add_argument("--seed-parent-id", type=str, default=None, help="Held-out test parent_id (defaults to first test parent)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--branching-factor", type=int, default=3)
    ap.add_argument("--n-samples-per-node", type=int, default=64)
    ap.add_argument("--max-verify-per-node", type=int, default=12)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_ckpt = torch.load(args.sampler_ckpt, map_location=device, weights_only=False)
    sampler = NexusConservedFlow(SamplerConfig.from_dict(s_ckpt["model_cfg"])).to(device)
    sampler.load_state_dict(s_ckpt["ema"])
    sampler.eval()

    sim_ckpt = torch.load(args.simulator_ckpt, map_location=device, weights_only=False)
    simulator = EndpointSimulator(SimulatorConfig.from_dict(sim_ckpt["model_cfg"])).to(device)
    simulator.load_state_dict(sim_ckpt["ema"])
    simulator.eval()

    store = T1xCSRStore(args.cache)
    test_indices = np.flatnonzero(store.split == 2).tolist()
    seed_rxn = None
    for idx in test_indices:
        r = store.reaction(int(idx))
        if args.seed_parent_id is None or r["parent_id"] == args.seed_parent_id:
            seed_rxn = r
            break
    if seed_rxn is None:
        raise ValueError(f"Test parent {args.seed_parent_id!r} not found")

    z = seed_rxn["z"]
    adj_root = (seed_rxn["b_r"] > 0).astype(np.int8)
    np.fill_diagonal(adj_root, 0)

    # Optimize root geometry on AIMNet2
    root_engine = _get_aimnet(str(args.aimnet_model), z)
    tmp_root = Path(tempfile.mkdtemp(prefix="se_net_root_"))
    try:
        x_root_opt, e_root_ha = optimize_minimum(root_engine, seed_rxn["x_r"], tmp_root, maxiter=120)
        if x_root_opt is None or e_root_ha is None:
            x_root_opt = seed_rxn["x_r"].astype(np.float64)
            e_root_ha, _ = root_engine.energy_gradient_bohr(x_root_opt * BOHR_PER_ANGSTROM)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    root_id, root_key = canonical_state_id(z, adj_root, charge=0, multiplicity=1)
    net = ReactionNetworkGraph(root_id=root_id)
    net.add_or_get_node(
        NetworkNode(
            state_id=root_id,
            connectivity_key=root_key,
            z=z.tolist(),
            adj=adj_root.tolist(),
            b_matrix=seed_rxn["b_r"].tolist(),
            x_opt=x_root_opt.tolist(),
            energy_hartree=float(e_root_ha),
            charge=0,
            multiplicity=1,
            discovered_round=0,
            expanded=False,
        )
    )

    gen = torch.Generator(device=device).manual_seed(args.seed)
    round_logs: list[dict[str, Any]] = []
    edge_counter = 0
    total_grad_calls = int(root_engine.calls)
    total_verified_attempted = 0
    total_productive = 0

    for rnd in range(1, args.rounds + 1):
        net.recompute_route_priorities(max_depth=args.rounds + 1)
        to_expand = net.select_next_batch(1 if rnd == 1 else args.branching_factor)
        if not to_expand:
            break

        rnd_record: dict[str, Any] = {
            "round": rnd,
            "expanded_nodes": [],
            "new_nodes_discovered": 0,
            "new_productive_edges": 0,
        }

        for node in to_expand:
            node_adj = np.asarray(node.adj, dtype=np.int8)
            node_x = np.asarray(node.x_opt, dtype=np.float64) if node.x_opt is not None else None
            node_b = (
                np.asarray(node.b_matrix, dtype=np.int64)
                if node.b_matrix is not None
                else _infer_be_from_geometry(z, node_x, node_adj)
            )
            rv = _build_reactant_view(z, node_b, node_x, device)
            sampled = sample_single_ended(
                sampler, rv, n_samples=args.n_samples_per_node, nfe=50, generator=gen
            )
            cand_xs = [sampled["x"][k].cpu().numpy().astype(np.float64) for k in range(args.n_samples_per_node)]

            # Stage 1: Geometrical clustering
            cl = geometrical_cluster_select(cand_xs, z, rmsd_cutoff=0.15, max_per_cluster=2)
            cl_idx = cl["selected_indices"]

            # Stage 2: EndpointSimulator connectivity gate on cluster reps
            sim_preds = predict_endpoints_batch(
                simulator, [z] * len(cl_idx), [cand_xs[i] for i in cl_idx], device=str(device)
            )
            sim_elig = [False] * len(cand_xs)
            fams: list[str | None] = [None] * len(cand_xs)
            cpairs: list[tuple[tuple[int, int], ...]] = [()] * len(cand_xs)
            for idx_local, sp in zip(cl_idx, sim_preds):
                conn = classify_endpoint_connection(node_adj, sp["adj_minus"], sp["adj_plus"])
                if conn["label"] == "one_R" and conn["productive"] and conn["adj_product"] is not None:
                    sim_elig[idx_local] = True
                    fams[idx_local] = canonical_change_family(node_adj, conn["adj_product"])
                    cpairs[idx_local] = conn["changed_pairs"]

            elig_indices = [i for i, ok in enumerate(sim_elig) if ok]
            if not elig_indices:
                elig_indices = cl_idx[: args.max_verify_per_node]
                for i in elig_indices:
                    sim_elig[i] = True
                    fams[i] = f"CL_{cl['cluster_ids'][i]}"

            # Stage 3: AIMNet2 SPE window + within-family FPS
            spe_engine = _get_aimnet(str(args.aimnet_model), z)
            spe_vals: list[float | None] = [None] * len(cand_xs)
            for i in elig_indices:
                try:
                    spe_vals[i] = spe_engine.energy_kcal_angstrom(cand_xs[i])
                except Exception:
                    spe_vals[i] = None
            total_grad_calls += int(spe_engine.calls)

            fps = spe_window_and_family_fps(
                cand_xs, z, spe_vals, fams, cpairs, window_kcal=60.0, max_per_family=2, eligible_mask=sim_elig
            )
            verify_indices = fps["selected_indices"][: args.max_verify_per_node]

            # Stage 4: Parallel AIMNet2 TS opt + freq + bidirectional IRC
            tasks = [
                {
                    "cand_idx": i,
                    "z": z.tolist(),
                    "x_init": cand_xs[i].tolist(),
                    "adj_r": node_adj.tolist(),
                    "e_reactant_hartree": node.energy_hartree,
                    "model_path": str(args.aimnet_model),
                }
                for i in verify_indices
            ]
            verdicts = []
            with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as ex:
                for fut in as_completed([ex.submit(_verify_worker, t) for t in tasks]):
                    verdicts.append(fut.result())

            node_prod = 0
            for v in verdicts:
                total_verified_attempted += 1
                total_grad_calls += int(v.get("gradient_calls", 0))
                if v["status"] == "PRODUCTIVE_TS_PASS" and v.get("adj_product") is not None:
                    total_productive += 1
                    node_prod += 1
                    adj_p = np.asarray(v["adj_product"], dtype=np.int8)
                    x_p = np.asarray(v["x_prod_opt"], dtype=np.float64) if v.get("x_prod_opt") is not None else None
                    e_p = v.get("e_prod_hartree")
                    b_p = _infer_be_from_geometry(z, x_p, adj_p) if x_p is not None else None
                    tgt_id, tgt_key = canonical_state_id(z, adj_p, charge=0, multiplicity=1)
                    _, is_new = net.add_or_get_node(
                        NetworkNode(
                            state_id=tgt_id,
                            connectivity_key=tgt_key,
                            z=z.tolist(),
                            adj=adj_p.tolist(),
                            b_matrix=b_p.tolist() if b_p is not None else None,
                            x_opt=x_p.tolist() if x_p is not None else None,
                            energy_hartree=e_p,
                            charge=0,
                            multiplicity=1,
                            discovered_round=rnd,
                        )
                    )
                    if is_new:
                        rnd_record["new_nodes_discovered"] += 1
                    edge_counter += 1
                    net.add_edge(
                        NetworkEdge(
                            edge_id=f"edge_{edge_counter:04d}",
                            source_id=node.state_id,
                            target_id=tgt_id,
                            barrier_kcal=float(v["barrier_kcal"]) if v.get("barrier_kcal") is not None else float("nan"),
                            imag_freq_cm1=float(v["imag_freq_cm1"]),
                            changed_pairs=v["changed_pairs"],
                            discovered_round=rnd,
                            engine="aimnet2_rxn",
                            x_ts_opt=v["x_ts_opt"],
                        )
                    )
                    rnd_record["new_productive_edges"] += 1

            node.expanded = True
            node.expansion_round = rnd
            rnd_record["expanded_nodes"].append({
                "state_id": node.state_id,
                "connectivity_key": node.connectivity_key,
                "route_score_before": node.best_route_score,
                "raw_samples": args.n_samples_per_node,
                "after_cluster": len(cl_idx),
                "after_sim_one_r": sum(sim_elig),
                "verified_attempted": len(verdicts),
                "productive_verified": node_prod,
            })

        round_logs.append(rnd_record)

    net.recompute_route_priorities(max_depth=args.rounds + 1)
    summary = {
        "schema": "xtbflow-kinetic-network-exploration/v1",
        "seed_parent_id": seed_rxn["parent_id"],
        "seed_formula": seed_rxn["formula"],
        "seed_smiles_r": seed_rxn["smiles_r"],
        "sampler_ckpt": str(args.sampler_ckpt),
        "simulator_ckpt": str(args.simulator_ckpt),
        "aimnet_model": str(args.aimnet_model),
        "rounds_requested": args.rounds,
        "branching_factor": args.branching_factor,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "total_gradient_calls": total_grad_calls,
        "total_verified_attempted": total_verified_attempted,
        "total_productive_ts": total_productive,
        "productive_verification_rate": total_productive / max(1, total_verified_attempted),
        "round_logs": round_logs,
        "network": net.to_summary_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Save optimized 3D geometries for downstream DFT single-point cross-validation and 3D plotting.
    geoms_payload = {
        "schema": "xtbflow-kinetic-network-geoms/v1",
        "z": z.tolist(),
        "nodes": {
            sid: {
                "connectivity_key": n.connectivity_key,
                "energy_hartree": n.energy_hartree,
                "x_opt": n.x_opt,
            }
            for sid, n in net.nodes.items()
        },
        "edges": [
            {
                "edge_id": e.edge_id,
                "source_id": e.source_id,
                "target_id": e.target_id,
                "barrier_kcal": e.barrier_kcal,
                "imag_freq_cm1": e.imag_freq_cm1,
                "x_ts_opt": e.x_ts_opt,
            }
            for e in net.edges
        ],
    }
    args.out.with_suffix(".geoms.json").write_text(json.dumps(geoms_payload), encoding="utf-8")
    print(json.dumps({
        "seed_formula": summary["seed_formula"],
        "seed_smiles_r": summary["seed_smiles_r"],
        "n_nodes": summary["network"]["n_nodes"],
        "n_edges": summary["network"]["n_edges"],
        "total_verified_attempted": total_verified_attempted,
        "total_productive_ts": total_productive,
        "productive_verification_rate": summary["productive_verification_rate"],
        "wall_seconds": summary["wall_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
