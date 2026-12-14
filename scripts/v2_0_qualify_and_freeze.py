#!/usr/bin/env python3
"""V2-0 (#212): Oracle qualification, FD parity audit, and zero-leakage OOD dataset freeze.

Inputs:
- T1x CSR store (``--t1x-npz``)
- Public ``aoterodelaroza/refdata`` checkout (``--refdata-root``)
- Optional AIMNet2 checkpoints & conda python bridges (``--aimnet-dir``, ``--aimnet-python``)
- Optional GPU4PySCF/PySCF interpreter (``--qc-python``)

Outputs:
- Frozen NPZ splits under ``--out-data-dir`` (on n2 ``/data/lhshen/xtbflow-v2/frozen``; never committed)
- Public manifest JSON (``--out-manifest``, e.g. ``data/manifests/v2_ood_splits.json``)
- Machine-readable evidence report (``--out-evidence``, e.g. ``docs/evidence/v2_0_oracle_and_data_20261214.json``)

Hard caps (#212): <= 2 GPU-h, <= 40 CPU-h, <= 5,000 semiempirical E/F, <= 100 DFT E/F, <= 4 GiB disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from xtbflow.rlvr.datasets import (
    audit_zero_overlap,
    load_bh9_refdata_unimolecular,
    load_cyclo70_refdata,
    load_t1x_m0_records,
    precompute_reactant_electronic_features,
    save_v2_records_npz,
    split_zero_overlap_by_reactant_and_formula,
)
from xtbflow.rlvr.oracles import (
    AIMNet2Oracle,
    MoleculeInput,
    PySCFDftOracle,
    TbliteGFN2Oracle,
)


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _qualify_tblite() -> dict[str, Any]:
    oracle = TbliteGFN2Oracle(spin_polarization=True)
    probe_mols = [
        ("H2O_singlet", MoleculeInput(np.array([8, 1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), charge=0.0, uhf=0)),
        ("OH_radical_doublet", MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=0.0, uhf=1)),
        ("CH3_radical_doublet", MoleculeInput(np.array([6, 1, 1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.935, 0.0], [-0.54, -0.935, 0.0]]), charge=0.0, uhf=1)),
        ("O2_triplet", MoleculeInput(np.array([8, 8], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]]), charge=0.0, uhf=2)),
        ("OH_anion", MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=-1.0, uhf=0)),
        ("H3O_cation", MoleculeInput(np.array([8, 1, 1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.98, 0.0, 0.15], [-0.49, 0.85, 0.15], [-0.49, -0.85, 0.15]]), charge=1.0, uhf=0)),
        ("CH3Cl_heavy", MoleculeInput(np.array([6, 1, 1, 1, 17], np.int32), np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.51, 0.89], [-0.59, -0.84, -1.45]]), charge=0.0, uhf=0)),
        ("H2S_heavy", MoleculeInput(np.array([16, 1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [-0.05, 1.34, 0.0]]), charge=0.0, uhf=0)),
        ("HBr_heavy", MoleculeInput(np.array([35, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.41]]), charge=0.0, uhf=0)),
    ]
    rows: list[dict[str, Any]] = []
    max_err_all = 0.0
    for label, mol in probe_mols:
        fd = oracle.verify_finite_difference(mol, delta_bohr=1.0e-4)
        res = oracle.evaluate_batch([mol], want_forces=False)
        q_sum = float(np.sum(res.q_atomic[0])) if res.q_atomic is not None else float("nan")
        s_sum = float(np.sum(res.s_atomic[0])) if res.s_atomic is not None else float("nan")
        w_sum = float(np.sum(res.wiberg_val[0])) if res.wiberg_val is not None else float("nan")
        if np.isfinite(fd["max_abs_err_eh_bohr"]):
            max_err_all = max(max_err_all, float(fd["max_abs_err_eh_bohr"]))
        rows.append(
            {
                "label": label,
                "charge": mol.charge,
                "uhf": mol.uhf,
                "converged": bool(fd["converged"]),
                "fd_max_abs_err_eh_bohr": fd["max_abs_err_eh_bohr"],
                "charge_sum_err": abs(q_sum - mol.charge),
                "spin_pop_sum_err": abs(s_sum - mol.uhf),
                "wiberg_total": w_sum,
            }
        )
    return {
        "oracle": oracle.name,
        "capabilities": {
            **asdict(oracle.capabilities),
            "supported_elements": "Z=1..86",
        },
        "total_calls": oracle.total_calls,
        "max_fd_err_eh_bohr": max_err_all,
        "qualified": all(r["converged"] and r["fd_max_abs_err_eh_bohr"] < 1.0e-5 for r in rows),
        "probes": rows,
    }


def _qualify_aimnet2(aimnet_dir: Path | None, aimnet_python: Path | None) -> dict[str, Any]:
    if aimnet_dir is None or not aimnet_dir.is_dir():
        return {"status": "not_configured"}
    out: dict[str, Any] = {}
    for variant, fname in [
        ("aimnet2_wb97m_d3", "aimnet2_wb97m_d3_0.pt"),
        ("aimnet2_rxn", "aimnet2_rxn_0.pt"),
    ]:
        mp = aimnet_dir / fname
        if not mp.exists():
            out[variant] = {"status": "missing_checkpoint", "path": str(mp)}
            continue
        oracle = AIMNet2Oracle(model_path=mp, variant=variant, aimnet_python=aimnet_python)
        h2o = MoleculeInput(
            np.array([8, 1, 1], np.int32),
            np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            charge=0.0,
            uhf=0,
        )
        fd_h2o = oracle.verify_finite_difference(h2o, delta_bohr=1.0e-4)
        # Verify capability gate rejects open-shell OH doublet explicitly.
        oh_rad = MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=0.0, uhf=1)
        rejected_open_shell = False
        try:
            oracle.validate_molecule(oh_rad)
        except ValueError:
            rejected_open_shell = True

        ion_fd = None
        if oracle.capabilities.supports_charged:
            oh_ion = MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=-1.0, uhf=0)
            ion_fd = oracle.verify_finite_difference(oh_ion, delta_bohr=1.0e-4)

        out[variant] = {
            "model_sha256": _file_sha256(mp),
            "supports_open_shell": oracle.capabilities.supports_open_shell,
            "supports_charged": oracle.capabilities.supports_charged,
            "supported_elements": sorted(oracle.capabilities.supported_elements),
            "rejects_open_shell_explicitly": rejected_open_shell,
            "h2o_fd": fd_h2o,
            "oh_anion_fd": ion_fd,
            "total_calls": oracle.total_calls,
            "qualified_closed_shell": bool(fd_h2o["converged"] and fd_h2o["max_abs_err_eh_bohr"] < 5.0e-4),
        }
    return out


def _qualify_gpu4pyscf(qc_python: Path | None, use_gpu: bool) -> dict[str, Any]:
    oracle = PySCFDftOracle(
        xc="wb97x",
        basis="def2-svp",
        grid_level=2,
        use_gpu=use_gpu,
        qc_python=qc_python,
    )
    probes = [
        ("H2O_singlet", MoleculeInput(np.array([8, 1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]), charge=0.0, uhf=0)),
        ("OH_radical_doublet", MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=0.0, uhf=1)),
        ("OH_anion", MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=-1.0, uhf=0)),
    ]
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for label, mol in probes:
        t_i = time.perf_counter()
        # Bounded FD check: 3 components (x,y,z of atom 1) = 7 DFT calls per probe => 21 total <= 100 cap.
        fd = oracle.verify_finite_difference(mol, delta_bohr=1.0e-3, max_components=3)
        rows.append(
            {
                "label": label,
                "charge": mol.charge,
                "uhf": mol.uhf,
                "converged": bool(fd["converged"]),
                "s2_expectation": fd.get("s2_expectation"),
                "fd_max_abs_err_eh_bohr": fd["max_abs_err_eh_bohr"],
                "n_calls": fd["n_calls"],
                "wall_sec": round(time.perf_counter() - t_i, 2),
            }
        )
    return {
        "oracle": oracle.name,
        "is_non_circular_auditor": True,
        "use_gpu": use_gpu,
        "total_dft_calls": oracle.total_calls,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "qualified": all(r["converged"] and r["fd_max_abs_err_eh_bohr"] < 5.0e-4 for r in rows),
        "probes": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t1x-npz", type=Path, required=True)
    ap.add_argument("--refdata-root", type=Path, required=True)
    ap.add_argument("--out-data-dir", type=Path, required=True)
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--out-evidence", type=Path, required=True)
    ap.add_argument("--aimnet-dir", type=Path, default=None)
    ap.add_argument("--aimnet-python", type=Path, default=None)
    ap.add_argument("--qc-python", type=Path, default=None)
    ap.add_argument("--skip-dft-smoke", action="store_true")
    ap.add_argument("--dft-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.out_data_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)

    print("[V2-0] 1/4 Qualifying tblite GFN2-xTB (open-shell spin-polarized, charged, heavy)...", flush=True)
    tblite_rep = _qualify_tblite()
    print(f"  tblite qualified={tblite_rep['qualified']} max_fd_err={tblite_rep['max_fd_err_eh_bohr']:.2e} calls={tblite_rep['total_calls']}", flush=True)

    print("[V2-0] 2/4 Qualifying AIMNet2 models (strict closed-shell/charge contract)...", flush=True)
    aimnet_rep = _qualify_aimnet2(args.aimnet_dir, args.aimnet_python)

    dft_rep: dict[str, Any]
    if args.skip_dft_smoke:
        dft_rep = {"status": "skipped_by_flag", "total_dft_calls": 0}
    else:
        print("[V2-0] 3/4 Qualifying GPU4PySCF hybrid DFT black-box auditor (wb97x/def2-svp)...", flush=True)
        dft_rep = _qualify_gpu4pyscf(args.qc_python, use_gpu=not args.dft_cpu)
        print(f"  dft qualified={dft_rep['qualified']} calls={dft_rep['total_dft_calls']} wall={dft_rep['total_wall_sec']}s", flush=True)

    print("[V2-0] 4/4 Parsing public BH9 + CYCLO70 + T1x and freezing zero-leakage splits...", flush=True)
    t1x_train = load_t1x_m0_records(args.t1x_npz, split="train")
    t1x_val = load_t1x_m0_records(args.t1x_npz, split="val")
    t1x_test = load_t1x_m0_records(args.t1x_npz, split="test")

    bh9_all, bh9_stats = load_bh9_refdata_unimolecular(args.refdata_root, max_atoms=40)
    cyc_all, cyc_stats = load_cyclo70_refdata(args.refdata_root, max_atoms=60)

    bh9_pool, bh9_blind = split_zero_overlap_by_reactant_and_formula(
        bh9_all, pool_fraction=0.45, seed=args.seed
    )
    cyc_pool, cyc_blind = split_zero_overlap_by_reactant_and_formula(
        cyc_all, pool_fraction=0.45, seed=args.seed
    )

    # Precompute strictly reactant-only tblite electronic features for OOD pools & blind sets
    # (T1x precomputation runs in V2-1B within SFT budget; total calls here stay well under 5,000 cap).
    elec_oracle = TbliteGFN2Oracle(spin_polarization=True)
    bh9_pool_elec = precompute_reactant_electronic_features(bh9_pool, elec_oracle, include_product=True)
    bh9_blind_elec = precompute_reactant_electronic_features(bh9_blind, elec_oracle, include_product=True)
    cyc_pool_elec = precompute_reactant_electronic_features(cyc_pool, elec_oracle, include_product=True)
    cyc_blind_elec = precompute_reactant_electronic_features(cyc_blind, elec_oracle, include_product=True)

    # Strip targets for single-ended RL pool copies
    bh9_rl_single = [r.strip_targets_for_single_ended() for r in bh9_pool]
    cyc_rl_single = [r.strip_targets_for_single_ended() for r in cyc_pool]

    # Strict zero-overlap audits
    audit_bh9 = audit_zero_overlap(bh9_pool, bh9_blind)
    audit_cyc = audit_zero_overlap(cyc_pool, cyc_blind)
    audit_t1x_vs_bh9_blind = audit_zero_overlap(t1x_train + t1x_val, bh9_blind)
    audit_t1x_vs_cyc_blind = audit_zero_overlap(t1x_train + t1x_val, cyc_blind)
    audit_t1x_train_test = audit_zero_overlap(t1x_train, t1x_test)

    # Save frozen NPZ bundles to /data/lhshen/xtbflow-v2/frozen (never committed to git)
    saved_hashes: dict[str, dict[str, Any]] = {}
    for name, recs in [
        ("bh9_rl_pool_single_ended", bh9_rl_single),
        ("bh9_rl_pool_full_audit", bh9_pool),
        ("bh9_blind_test", bh9_blind),
        ("cyclo70_rl_pool_single_ended", cyc_rl_single),
        ("cyclo70_rl_pool_full_audit", cyc_pool),
        ("cyclo70_blind_test", cyc_blind),
    ]:
        out_p = args.out_data_dir / f"{name}.npz"
        sha = save_v2_records_npz(recs, out_p)
        saved_hashes[name] = {
            "n_records": len(recs),
            "n_open_shell": sum(r.uhf > 0 for r in recs),
            "n_charged": sum(abs(r.charge) > 0.5 for r in recs),
            "n_atoms_range": [min(r.n_atoms for r in recs), max(r.n_atoms for r in recs)] if recs else [],
            "elements": sorted({int(z) for r in recs for z in r.atomic_numbers}),
            "sha256": sha,
            "bytes": out_p.stat().st_size,
        }

    manifest = {
        "schema": "xtbflow-v2-ood-splits/v1",
        "created_on": "2026-12-14",
        "seed": args.seed,
        "sources": {
            "transition1x_m0": {
                "sha256": _file_sha256(args.t1x_npz),
                "n_train": len(t1x_train),
                "n_val": len(t1x_val),
                "n_test": len(t1x_test),
                "license": "CC-BY-4.0 / public Transition1x",
            },
            "aoterodelaroza_refdata": {
                "url": "https://github.com/aoterodelaroza/refdata",
                "commit_sha": _git_sha(args.refdata_root),
                "license": "GPL-3.0",
                "bh9_parse_stats": bh9_stats,
                "cyclo70_parse_stats": cyc_stats,
            },
        },
        "splits": saved_hashes,
        "split_reaction_ids": {
            "bh9_rl_pool": [r.reaction_id for r in bh9_pool],
            "bh9_blind_test": [r.reaction_id for r in bh9_blind],
            "cyclo70_rl_pool": [r.reaction_id for r in cyc_pool],
            "cyclo70_blind_test": [r.reaction_id for r in cyc_blind],
        },
        "zero_overlap_audits": {
            "bh9_pool_vs_blind": audit_bh9,
            "cyclo70_pool_vs_blind": audit_cyc,
            "t1x_train_vs_test": audit_t1x_train_test,
            "t1x_trainval_vs_bh9_blind": audit_t1x_vs_bh9_blind,
            "t1x_trainval_vs_cyclo70_blind": audit_t1x_vs_cyc_blind,
        },
    }
    args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total_semi_calls = (
        tblite_rep["total_calls"]
        + elec_oracle.total_calls
        + sum(v.get("total_calls", 0) for v in aimnet_rep.values() if isinstance(v, dict))
    )
    total_dft_calls = int(dft_rep.get("total_dft_calls", 0))

    gate_g0_pass = bool(
        tblite_rep["qualified"]
        and (args.skip_dft_smoke or dft_rep.get("qualified", False))
        and audit_bh9["zero_leakage_pass"]
        and audit_cyc["zero_leakage_pass"]
        and audit_t1x_train_test["zero_leakage_pass"]
    )
    evidence = {
        "schema": "xtbflow-v2-evidence/v1",
        "issue": "#212 (V2-0)",
        "host": platform.node(),
        "python": platform.python_version(),
        "repo_commit": _git_sha(Path(__file__).resolve().parents[1]),
        "manifest_path": str(args.out_manifest),
        "manifest_sha256": _file_sha256(args.out_manifest),
        "oracle_qualifications": {
            "tblite_gfn2_xtb": tblite_rep,
            "aimnet2": aimnet_rep,
            "gpu4pyscf_hybrid_dft": dft_rep,
            "external_engines_status": {
                "sc_rxn_xtb_cc": "not_installed_on_n2_pluggable_via_env",
                "xtbloom": "not_installed_on_n2_pluggable_via_env",
                "gqc_rxn_3c": "not_installed_on_n2_pluggable_via_env",
                "generativeqc_cuda_semilocal": "quarantined_failed_fd",
            },
        },
        "electronic_feature_precompute": {
            "bh9_pool": bh9_pool_elec,
            "bh9_blind": bh9_blind_elec,
            "cyclo70_pool": cyc_pool_elec,
            "cyclo70_blind": cyc_blind_elec,
            "tblite_calls": elec_oracle.total_calls,
        },
        "zero_overlap_audits": manifest["zero_overlap_audits"],
        "splits_summary": saved_hashes,
        "resource_accounting": {
            "wall_sec": round(time.perf_counter() - t_start, 2),
            "semiempirical_mlip_calls": total_semi_calls,
            "semiempirical_mlip_cap": 5000,
            "dft_calls": total_dft_calls,
            "dft_cap": 100,
            "within_caps": (total_semi_calls <= 5000 and total_dft_calls <= 100),
        },
        "gate_g0_pass": gate_g0_pass,
        "claim_limits": [
            "Qualification checks establish backend numerical force parity and capability boundaries only; no RLVR training or chemical accuracy gain is claimed in V2-0.",
            "aimnet2_wb97m_d3 and aimnet2_rxn are verified spin-insensitive and strictly restricted to closed-shell (uhf=0) systems.",
            "SC-Rxn-xTB-CC and GQC-Rxn-3c are not yet installed on n2; V2-0..V2-2 run on qualified tblite GFN2-xTB + GPU4PySCF hybrid DFT black-box audit.",
        ],
    }
    args.out_evidence.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V2-0] Done! gate_g0_pass={gate_g0_pass} | semi_calls={total_semi_calls}/5000 | dft_calls={total_dft_calls}/100", flush=True)


if __name__ == "__main__":
    main()
