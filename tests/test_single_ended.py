"""Comprehensive unit tests for xtbflow.single_ended (ReactNexus optimizations)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from xtbflow.single_ended.explorer import NetworkEdge, NetworkNode, ReactionNetworkGraph, canonical_state_id, route_priority_score
from xtbflow.single_ended.graph_features import (
    compute_atom_topo_features,
    harmonic_prior_sample,
    kabsch_align_torch,
    perceive_connectivity_graph,
    shortest_path_distances,
)
from xtbflow.single_ended.metrics import wilson_ci
from xtbflow.single_ended.sampler import (
    NexusConservedFlow,
    SamplerConfig,
    compute_sampler_loss,
    project_conserved,
    sample_single_ended,
)
from xtbflow.single_ended.screening import (
    geometrical_cluster_select,
    kabsch_rmsd_subset,
    spe_window_and_family_fps,
)
from xtbflow.single_ended.simulator import (
    EndpointSimulator,
    SimulatorConfig,
    classify_endpoint_connection,
    compute_simulator_loss,
)
from xtbflow.single_ended.verifier import harmonic_frequencies_cm1, is_strict_first_order_saddle


def _random_so3(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diag(r))[None, :]
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(torch.float32)


def _toy_batch() -> dict[str, torch.Tensor]:
    # Formaldehyde-like 4-atom molecule: C(0)=O(1), C(0)-H(2), C(0)-H(3)
    z_raw = np.array([6, 8, 1, 1], dtype=np.int64)
    b_r = np.array(
        [
            [0, 2, 1, 1],
            [2, 4, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    # Product: CO + H2 (C(0)≡O(1) with 2 lone pairs on C and 2 on O, H(2)-H(3))
    b_p = np.array(
        [
            [2, 3, 0, 0],
            [3, 2, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=np.float32,
    )
    assert float(b_r.sum()) == float(b_p.sum()) == 12.0
    x_r = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.21, 0.0], [-0.94, -0.58, 0.0], [0.94, -0.58, 0.0]],
        dtype=np.float32,
    )
    x_r -= x_r.mean(axis=0, keepdims=True)
    x_ts = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.16, 0.0], [-0.50, -1.10, 0.15], [0.45, -1.05, -0.15]],
        dtype=np.float32,
    )
    x_ts -= x_ts.mean(axis=0, keepdims=True)
    x_p = np.array(
        [[0.0, 0.2, 0.0], [0.0, 1.33, 0.0], [-0.37, -1.8, 0.0], [0.37, -1.8, 0.0]],
        dtype=np.float32,
    )
    x_p -= x_p.mean(axis=0, keepdims=True)

    adj_r = (b_r > 0.5).astype(np.int64)
    np.fill_diagonal(adj_r, 0)
    spd = shortest_path_distances(adj_r)
    topo = compute_atom_topo_features(z_raw, b_r, charge=0, multiplicity=1)
    z_idx = torch.tensor([[2, 4, 1, 1]], dtype=torch.long)
    return {
        "z": z_idx,
        "atom_mask": torch.ones((1, 4), dtype=torch.bool),
        "x_r": torch.from_numpy(x_r)[None],
        "x_ts": torch.from_numpy(x_ts)[None],
        "x_p": torch.from_numpy(x_p)[None],
        "b_r": torch.from_numpy(b_r)[None],
        "b_p": torch.from_numpy(b_p)[None],
        "atom_topo": torch.from_numpy(topo)[None],
        "spd": torch.from_numpy(spd)[None],
        "charge": torch.zeros(1, dtype=torch.float32),
        "multiplicity": torch.ones(1, dtype=torch.float32),
        "index": torch.zeros(1, dtype=torch.long),
    }


def test_harmonic_prior_centered_and_bonded_closer_than_nonbonded() -> None:
    # Linear chain of 6 atoms: 0-1-2-3-4-5
    b = torch.zeros((64, 6, 6))
    for i in range(5):
        b[:, i, i + 1] = 1.0
        b[:, i + 1, i] = 1.0
    mask = torch.ones((64, 6), dtype=torch.bool)
    gen = torch.Generator().manual_seed(42)
    x = harmonic_prior_sample(b, mask, r_bond=1.5, r_pair=20.0, generator=gen)
    assert torch.allclose(x.mean(dim=1), torch.zeros(64, 3), atol=1.0e-5)
    d_bonded = torch.norm(x[:, 0] - x[:, 1], dim=-1).mean().item()
    d_far = torch.norm(x[:, 0] - x[:, 5], dim=-1).mean().item()
    assert d_bonded < d_far
    assert d_bonded < 2.0


def test_kabsch_align_proper_rotation_recovers_exact_geometry() -> None:
    batch = _toy_batch()
    x_ts = batch["x_ts"]
    rot = _random_so3(7)
    mobile = x_ts @ rot.T + torch.tensor([[[1.5, -2.0, 0.7]]])
    aligned = kabsch_align_torch(mobile, x_ts, batch["atom_mask"])
    assert torch.allclose(aligned, x_ts, atol=1.0e-5)


@pytest.mark.parametrize(
    ("prior_type", "condition_on_x_r"),
    [
        ("harmonic_around_xr", True),
        ("graph_harmonic", False),
    ],
)
def test_sampler_se3_equivariance_and_exact_electron_conservation(
    prior_type: str, condition_on_x_r: bool
) -> None:
    torch.manual_seed(11)
    batch = _toy_batch()
    cfg = SamplerConfig(
        scalar_dim=32,
        vector_dim=8,
        edge_dim=16,
        n_layers=2,
        parameterization="x1",
        prior_type=prior_type,
        condition_on_x_r=condition_on_x_r,
        kabsch_align_prior=(prior_type == "graph_harmonic"),
    )
    model = NexusConservedFlow(cfg).eval()
    rot = _random_so3(19)
    t = torch.tensor([0.35])
    x_cur = batch["x_ts"] + 0.1 * torch.randn_like(batch["x_ts"])
    x_cur = x_cur - x_cur.mean(dim=1, keepdim=True)
    b_cur = batch["b_r"] + project_conserved(torch.randn_like(batch["b_r"]) * 0.1, batch["atom_mask"])

    out1 = model(
        batch["z"],
        batch["atom_mask"],
        x_cur,
        b_cur,
        batch["b_r"],
        t,
        x_r=batch["x_r"] if condition_on_x_r else None,
        atom_topo=batch["atom_topo"],
        spd=batch["spd"],
        charge=batch["charge"],
        multiplicity=batch["multiplicity"],
    )
    out2 = model(
        batch["z"],
        batch["atom_mask"],
        x_cur @ rot.T,
        b_cur,
        batch["b_r"],
        t,
        x_r=(batch["x_r"] @ rot.T) if condition_on_x_r else None,
        atom_topo=batch["atom_topo"],
        spd=batch["spd"],
        charge=batch["charge"],
        multiplicity=batch["multiplicity"],
    )
    # Exact SE(3)-equivariance on coordinates & invariance on BE matrix!
    assert torch.allclose(out1["x_pred"] @ rot.T, out2["x_pred"], atol=1.0e-4)
    assert torch.allclose(out1["b_pred"], out2["b_pred"], atol=1.0e-4)
    # Exact electron conservation
    assert torch.allclose(out1["b_pred"].sum(dim=(1, 2)), batch["b_r"].sum(dim=(1, 2)), atol=1.0e-5)
    # Exact symmetry of predicted BE matrix
    assert torch.allclose(out1["b_pred"], out1["b_pred"].transpose(1, 2), atol=1.0e-6)


def test_sampler_firewall_blocks_target_leakage_and_loss_backward() -> None:
    batch = _toy_batch()
    cfg = SamplerConfig(
        scalar_dim=32,
        vector_dim=8,
        edge_dim=16,
        n_layers=2,
        parameterization="x1",
        prior_type="graph_harmonic",
        condition_on_x_r=False,
        kabsch_align_prior=True,
    )
    model = NexusConservedFlow(cfg)
    losses = compute_sampler_loss(model, batch, generator=torch.Generator().manual_seed(3))
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    with pytest.raises(ValueError, match="Forbidden target fields"):
        sample_single_ended(model, batch, n_samples=2, nfe=4)

    rv = {k: v for k, v in batch.items() if k not in {"x_ts", "x_p", "b_p"}}
    sampled = sample_single_ended(model, rv, n_samples=3, nfe=4, generator=torch.Generator().manual_seed(5))
    assert sampled["x"].shape == (3, 4, 3)
    assert sampled["b_raw"].shape == (3, 4, 4)
    assert torch.allclose(sampled["b_raw"].sum(dim=(1, 2)), torch.full((3,), 12.0), atol=1.0e-4)


def test_simulator_equivariance_residual_identity_and_classification() -> None:
    torch.manual_seed(21)
    batch = _toy_batch()
    sim_batch = {
        "z": batch["z"],
        "atom_mask": batch["atom_mask"],
        "x_ts": batch["x_ts"],
        "x_minus": batch["x_r"],
        "x_plus": batch["x_p"],
        "charge": batch["charge"],
        "multiplicity": batch["multiplicity"],
    }
    sim = EndpointSimulator(SimulatorConfig(scalar_dim=32, vector_dim=8, edge_dim=16, n_layers=2)).eval()
    # Exact identity at tau=0 (ReactNexus S3.2)
    x0 = sim(batch["z"], batch["atom_mask"], batch["x_ts"], torch.tensor([0.0]))
    assert torch.allclose(x0, batch["x_ts"], atol=1.0e-5)

    # Exact SE(3)-equivariance at tau=+1
    rot = _random_so3(31)
    xp1 = sim(batch["z"], batch["atom_mask"], batch["x_ts"], torch.tensor([1.0]))
    xp2 = sim(batch["z"], batch["atom_mask"], batch["x_ts"] @ rot.T, torch.tensor([1.0]))
    assert torch.allclose(xp1 @ rot.T, xp2, atol=1.0e-4)

    # Loss and backward
    losses = compute_simulator_loss(sim, sim_batch, generator=torch.Generator().manual_seed(9))
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    # Connectivity perception & one_R / both_R / no_R classification
    z_raw = np.array([6, 8, 1, 1], dtype=np.int64)
    adj_r = perceive_connectivity_graph(z_raw, batch["x_r"][0].numpy())
    adj_p = perceive_connectivity_graph(z_raw, batch["x_p"][0].numpy())
    c_one = classify_endpoint_connection(adj_r, adj_r, adj_p)
    assert c_one["label"] == "one_R" and c_one["productive"]
    c_both = classify_endpoint_connection(adj_r, adj_r, adj_r)
    assert c_both["label"] == "both_R" and not c_both["productive"]
    c_none = classify_endpoint_connection(adj_r, adj_p, adj_p)
    assert c_none["label"] == "no_R" and not c_none["productive"]


def test_screening_clustering_and_spe_family_fps() -> None:
    z = np.array([6, 6, 8, 1, 1], dtype=np.int64)
    base = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.1, 1.1, 0.0], [-0.5, 0.9, 0.0], [1.5, -0.9, 0.0]])
    # 4 near-identical copies (cluster 1) + 2 shifted conformers (cluster 2)
    coords = [
        base,
        base + 0.01,
        base - 0.01,
        base + 0.02,
        base + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.0, 0.4, -0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        base + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.62], [0.0, 0.42, -0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    cl = geometrical_cluster_select(coords, z, rmsd_cutoff=0.15, max_per_cluster=2)
    assert cl["n_clusters"] == 2
    assert len(cl["selected_indices"]) == 4

    energies = [10.0, 12.0, 15.0, 80.0, 20.0, 22.0]  # 80.0 is outside +50 kcal/mol window!
    fams = ["0-1", "0-1", "0-1", "0-1", "1-2", "1-2"]
    pairs = [((0, 1),)] * 4 + [((1, 2),)] * 2
    res = spe_window_and_family_fps(coords, z, energies, fams, pairs, window_kcal=50.0, max_per_family=2)
    assert res["dispositions"][3] == "rejected_spe_window"
    assert 0 in res["selected_indices"]  # lowest SPE seeds family "0-1"
    assert 4 in res["selected_indices"]  # lowest SPE seeds family "1-2"
    assert len(res["selected_indices"]) == 4
    assert kabsch_rmsd_subset(base, base) == pytest.approx(0.0, abs=1e-7)


def test_kinetic_network_explorer_eq_s11_priority_and_consolidation() -> None:
    # ReactNexus Eq. S11: descending barriers [30, 10] -> 30 + 0.1 * 10 = 31.0
    assert route_priority_score([10.0, 30.0]) == pytest.approx(31.0)
    assert route_priority_score([25.0, 25.0]) == pytest.approx(27.5)
    assert route_priority_score([-1.0]) == float("inf")

    z = np.array([6, 8, 1, 1], dtype=np.int64)
    adj_r = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.int8)
    adj_p1 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.int8)
    adj_p2 = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int8)

    id_r, key_r = canonical_state_id(z, adj_r)
    id_p1, key_p1 = canonical_state_id(z, adj_p1)
    id_p2, key_p2 = canonical_state_id(z, adj_p2)
    assert len({id_r, id_p1, id_p2}) == 3

    net = ReactionNetworkGraph(root_id=id_r)
    net.add_or_get_node(NetworkNode(id_r, key_r, z.tolist(), adj_r.tolist(), None, None, -10.0, 0, 1, 0, expanded=True))
    net.add_or_get_node(NetworkNode(id_p1, key_p1, z.tolist(), adj_p1.tolist(), None, None, -9.9, 0, 1, 1))
    net.add_or_get_node(NetworkNode(id_p2, key_p2, z.tolist(), adj_p2.tolist(), None, None, -9.8, 0, 1, 1))
    net.add_edge(NetworkEdge("e1", id_r, id_p1, 45.0, -1200.0, [[0, 2]], 1, "aimnet2", []))
    net.add_edge(NetworkEdge("e2", id_r, id_p2, 22.0, -900.0, [[0, 3]], 1, "aimnet2", []))
    net.recompute_route_priorities()
    nxt = net.select_next_batch(branching_factor=1)
    assert len(nxt) == 1 and nxt[0].state_id == id_p2

    # Check harmonic frequency helper on simple diagonal Hessian
    h = np.eye(12) * 0.5
    h[0, 0] = -0.2
    freqs = harmonic_frequencies_cm1(z, np.array([[0., 0., 0.], [0., 1.2, 0.], [-0.9, -0.6, 0.], [0.9, -0.6, 0.]]), h)
    assert len(freqs) == 6
    assert is_strict_first_order_saddle(np.array([-800.0, 120.0, 350.0, 900.0]))
    assert not is_strict_first_order_saddle(np.array([-800.0, -120.0, 350.0]))
    lo, hi = wilson_ci(8, 10)
    assert 0.45 < lo < 0.8 < hi < 0.99
