"""Contract and invariant tests for xtbflow v2 oracles, geometry seeds, and zero-leakage datasets."""
from __future__ import annotations

import numpy as np
import pytest

from xtbflow.rlvr.datasets import (
    audit_zero_overlap,
    load_v2_records_npz,
    make_synthetic_v2_dataset,
    save_v2_records_npz,
    split_zero_overlap_by_reactant_and_formula,
)
from xtbflow.rlvr.geometry import (
    be_change_reaction_seed,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
)
from xtbflow.rlvr.oracles import (
    AIMNet2Oracle,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    build_oracle,
)


def test_harmonic_saddle_mock_fd_parity_and_rotation_invariance() -> None:
    rec = make_synthetic_v2_dataset(n_reactions=1, seed=7)[0]
    assert rec.p_coords_ang is not None and rec.ts_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    rng = np.random.default_rng(1)
    pos = rec.ts_coords_ang + rng.normal(0.0, 0.06, size=rec.ts_coords_ang.shape)
    mol = MoleculeInput(rec.atomic_numbers, pos, charge=0.0, uhf=0)

    fd = oracle.verify_finite_difference(mol, delta_bohr=1.0e-5)
    assert fd["converged"] is True
    assert fd["max_abs_err_eh_bohr"] < 1.0e-7

    e0, f0, _, _ = oracle.evaluate_one(mol, want_forces=True)
    assert f0 is not None
    q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    e_rot, f_rot, _, _ = oracle.evaluate_one(
        MoleculeInput(rec.atomic_numbers, pos @ q_mat.T, charge=0.0, uhf=0), want_forces=True
    )
    assert f_rot is not None
    assert abs(e_rot - e0) < 1.0e-12
    assert float(np.max(np.abs(f_rot - f0 @ q_mat.T))) < 1.0e-11


def test_closed_shell_aimnet2_rejects_open_shell_and_missing_external_fails_cleanly(tmp_path) -> None:
    dummy_pt = tmp_path / "dummy.pt"
    dummy_pt.write_bytes(b"placeholder")
    oracle = AIMNet2Oracle(model_path=dummy_pt, variant="aimnet2_wb97m_d3")
    rad = MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=0.0, uhf=1)
    with pytest.raises(ValueError, match="open-shell"):
        oracle.validate_molecule(rad)

    oracle_rxn = AIMNet2Oracle(model_path=dummy_pt, variant="aimnet2_rxn")
    anion = MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]), charge=-1.0, uhf=0)
    with pytest.raises(ValueError, match="net-charged"):
        oracle_rxn.validate_molecule(anion)

    with pytest.raises(RuntimeError, match="not installed"):
        build_oracle("sc_rxn_xtb_cc")


def test_single_ended_firewall_and_npz_roundtrip(tmp_path) -> None:
    recs = make_synthetic_v2_dataset(n_reactions=4, seed=2)
    stripped = [r.strip_targets_for_single_ended() for r in recs]
    for r in stripped:
        assert r.p_coords_ang is None
        assert r.ts_coords_ang is None
        assert r.b_p is None
        assert r.p_elec_cond is None
        assert r.ref_barrier_fwd_kcal is None
        assert r.b_r is not None
        assert r.reactant_graph_key.startswith("graph_")

    out_npz = tmp_path / "stripped.npz"
    sha = save_v2_records_npz(stripped, out_npz)
    assert len(sha) == 64
    reloaded = load_v2_records_npz(out_npz)
    assert len(reloaded) == len(stripped)
    assert all(r.p_coords_ang is None and r.ts_coords_ang is None for r in reloaded)


def test_canonical_keys_permutation_invariant_and_be_seed_direction() -> None:
    rec = make_synthetic_v2_dataset(n_reactions=1, seed=5)[0]
    assert rec.p_coords_ang is not None and rec.b_r is not None and rec.b_p is not None
    adj_r = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang)
    adj_p = covalent_adjacency(rec.atomic_numbers, rec.p_coords_ang)

    perm = np.array([2, 3, 0, 1], dtype=np.int64)
    g1, _ = canonical_graph_key(rec.atomic_numbers, adj_r, charge=0.0, uhf=0)
    g2, _ = canonical_graph_key(rec.atomic_numbers[perm], adj_r[np.ix_(perm, perm)], charge=0.0, uhf=0)
    assert g1 == g2

    c1, _ = canonical_channel_key(rec.atomic_numbers, adj_r, adj_p, charge=0.0, uhf=0)
    c2, _ = canonical_channel_key(
        rec.atomic_numbers[perm],
        adj_r[np.ix_(perm, perm)],
        adj_p[np.ix_(perm, perm)],
        charge=0.0,
        uhf=0,
    )
    assert c1 == c2

    # BE change seed should push breaking C(0)-H(1) apart and pull forming H(1)-O(2) together.
    delta_be = rec.b_p - rec.b_r
    seed = be_change_reaction_seed(rec.ts_coords_ang, delta_be)
    assert seed is not None
    assert abs(float(np.linalg.norm(seed)) - 1.0) < 1.0e-6
    assert float(np.max(np.abs(seed.mean(axis=0)))) < 1.0e-8
    # H(1) should move toward O(2) (+x direction)
    assert seed[1, 0] > 0.0


def test_zero_overlap_split_audits_cleanly() -> None:
    recs = make_synthetic_v2_dataset(n_reactions=6, seed=9)
    # Give distinct formulas to test formula-grouped splitting
    for i, r in enumerate(recs):
        r.formula = f"C{i+2}H{2*i+4}O"
        r.reactant_graph_key = f"graph_unique_{i}"
    pool, blind = split_zero_overlap_by_reactant_and_formula(recs, pool_fraction=0.5, seed=42)
    audit = audit_zero_overlap(pool, blind)
    assert audit["zero_leakage_pass"] is True
    assert audit["n_pool"] > 0 and audit["n_blind"] > 0
