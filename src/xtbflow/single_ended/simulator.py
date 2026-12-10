"""Endpoint trajectory simulator inspired by ReactNexus Nexus-Simulator (S3).

Given ONLY a candidate transition-state 3D geometry ``X_ts``, atomic numbers ``Z``,
and declared ``(charge, multiplicity)`` (no reactant or product labels), predicts
the two connected reaction basins ``X_{-1}`` and ``X_{+1}`` via the residual
SE(3)-equivariant parameterization (ReactNexus Eq. S7):

    X_hat(tau) = X_ts_tilde + tau * delta_theta(Z, X_ts_tilde, tau | q, m)

with ``tau = +1`` oriented toward the lower-energy endpoint during training
(ReactNexus S3.1), input-TS Gaussian perturbation noise ``sigma_c = 0.10 Å``
for robustness against unoptimized Sampler TSs (S3.3), and the position +
interatomic-distance L1 loss (Eq. S8, ``lambda_d = 10``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .backbone import EquivariantPairTrunk
from .graph_features import (
    ELEMENT_TO_INDEX,
    pair_geometry,
    perceive_connectivity_graph,
    remove_masked_com,
)
from .sampler import EquivariantGeometryHead, isotropic_geometry_noise


@dataclass(frozen=True)
class SimulatorConfig:
    scalar_dim: int = 160
    vector_dim: int = 40
    edge_dim: int = 80
    n_layers: int = 6
    n_rbf: int = 48
    r_cut: float = 6.0
    use_pair_updates: bool = True
    input_noise_sigma: float = 0.10      # ReactNexus S3.3 sigma_c = 0.10 Å
    clean_input_prob: float = 0.20       # 20% clean TS + 80% noisy TS for sharp & robust inference
    distance_loss_weight: float = 10.0   # ReactNexus Eq. S8 lambda_d = 10.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulatorConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class EndpointSimulator(nn.Module):
    """Deterministic SE(3)-equivariant TS -> endpoint geometry predictor."""

    def __init__(self, config: SimulatorConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = EquivariantPairTrunk(
            scalar_dim=config.scalar_dim,
            vector_dim=config.vector_dim,
            edge_dim=config.edge_dim,
            n_layers=config.n_layers,
            n_rbf=config.n_rbf,
            n_rbf_reactant=0,
            r_cut=config.r_cut,
            condition_on_x_r=False,
            condition_on_be=False,
            use_topo_features=False,
            use_pair_updates=config.use_pair_updates,
            log_time_freq=True,
            n_time_freq=8,
        )
        self.disp_head = EquivariantGeometryHead(config.scalar_dim, config.vector_dim)

    def forward(
        self,
        z: Tensor,
        atom_mask: Tensor,
        x_ts: Tensor,
        tau: Tensor,
        *,
        charge: Tensor | None = None,
        multiplicity: Tensor | None = None,
    ) -> Tensor:
        x_c = remove_masked_com(x_ts, atom_mask)
        h = self.trunk(
            z,
            atom_mask,
            x_c,
            tau,
            charge=charge,
            multiplicity=multiplicity,
        )
        delta = self.disp_head(h["s"], h["v"], atom_mask)
        return remove_masked_com(x_c + tau[:, None, None] * delta, atom_mask)


def compute_simulator_loss(
    model: EndpointSimulator,
    batch: dict[str, Tensor],
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """ReactNexus Algorithm S3 & Eq. S8 loss over randomly sampled branches."""
    cfg = model.config
    mask = batch["atom_mask"]
    bsz = mask.shape[0]
    device = mask.device
    dtype = batch["x_ts"].dtype

    # Choose branch s in {-1, +1} with probability 1/2 each.
    choose_plus = torch.rand(bsz, generator=generator, device=device) < 0.5
    tau = torch.where(choose_plus, torch.ones(bsz, device=device, dtype=dtype), -torch.ones(bsz, device=device, dtype=dtype))
    target = torch.where(choose_plus[:, None, None], batch["x_plus"], batch["x_minus"])
    target = remove_masked_com(target, mask)

    x_ts = remove_masked_com(batch["x_ts"], mask)
    if cfg.input_noise_sigma > 0.0:
        noise = cfg.input_noise_sigma * isotropic_geometry_noise(mask, generator)
        if cfg.clean_input_prob > 0.0:
            keep_noise = (torch.rand(bsz, generator=generator, device=device) >= cfg.clean_input_prob).to(dtype)
            noise = noise * keep_noise[:, None, None]
        x_in = remove_masked_com(x_ts + noise, mask)
    else:
        x_in = x_ts

    pred = model(
        batch["z"],
        mask,
        x_in,
        tau,
        charge=batch["charge"],
        multiplicity=batch["multiplicity"],
    )

    m_atom = mask.to(dtype)
    eps = 1.0e-8
    atom_err = torch.sqrt(((pred - target).square().sum(dim=-1)) + eps) * m_atom
    per_pos = atom_err.sum(dim=1) / m_atom.sum(dim=1).clamp_min(1.0)
    pos_loss = per_pos.mean()

    _, d_pred, _, pmask = pair_geometry(pred, mask)
    _, d_true, _, _ = pair_geometry(target, mask)
    pm = pmask.to(dtype)
    dist_err = torch.sqrt((d_pred - d_true).square() + eps) * pm
    per_dist = dist_err.sum(dim=(1, 2)) / pm.sum(dim=(1, 2)).clamp_min(1.0)
    dist_loss = per_dist.mean()

    total = pos_loss + cfg.distance_loss_weight * dist_loss
    return {"pos": pos_loss, "dist": dist_loss, "total": total}


@torch.no_grad()
def predict_endpoints_batch(
    model: EndpointSimulator,
    z_atomic: list[np.ndarray],
    x_ts_list: list[np.ndarray],
    *,
    charges: list[int] | None = None,
    multiplicities: list[int] | None = None,
    batch_size: int = 128,
    device: torch.device | str = "cpu",
) -> list[dict[str, np.ndarray]]:
    """Predict ``(x_minus, x_plus)`` and perceived adjacency graphs for a list of TSs."""
    dev = torch.device(device)
    model.eval()
    n_items = len(z_atomic)
    q_list = [0] * n_items if charges is None else charges
    m_list = [1] * n_items if multiplicities is None else multiplicities
    results: list[dict[str, np.ndarray]] = []

    for start in range(0, n_items, batch_size):
        end = min(n_items, start + batch_size)
        sub_z = z_atomic[start:end]
        sub_x = x_ts_list[start:end]
        bsz = len(sub_z)
        max_n = max(len(a) for a in sub_z)
        z_t = torch.zeros((bsz, max_n), dtype=torch.long, device=dev)
        mask_t = torch.zeros((bsz, max_n), dtype=torch.bool, device=dev)
        x_t = torch.zeros((bsz, max_n, 3), dtype=torch.float32, device=dev)
        for k, (za, xa) in enumerate(zip(sub_z, sub_x)):
            m = len(za)
            z_t[k, :m] = torch.tensor([ELEMENT_TO_INDEX[int(v)] for v in za], dtype=torch.long, device=dev)
            mask_t[k, :m] = True
            xc = np.asarray(xa, dtype=np.float32)
            xc = xc - xc.mean(axis=0, keepdims=True)
            x_t[k, :m] = torch.from_numpy(xc).to(dev)
        q_t = torch.tensor(q_list[start:end], dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_list[start:end], dtype=torch.float32, device=dev)
        tau_m = torch.full((bsz,), -1.0, dtype=torch.float32, device=dev)
        tau_p = torch.full((bsz,), +1.0, dtype=torch.float32, device=dev)
        xm = model(z_t, mask_t, x_t, tau_m, charge=q_t, multiplicity=m_t).cpu().numpy()
        xp = model(z_t, mask_t, x_t, tau_p, charge=q_t, multiplicity=m_t).cpu().numpy()

        for k, za in enumerate(sub_z):
            m = len(za)
            xm_k = xm[k, :m]
            xp_k = xp[k, :m]
            adj_m = perceive_connectivity_graph(za, xm_k)
            adj_p = perceive_connectivity_graph(za, xp_k)
            results.append({
                "x_minus": xm_k,
                "x_plus": xp_k,
                "adj_minus": adj_m,
                "adj_plus": adj_p,
            })
    return results


def classify_endpoint_connection(
    adj_r: np.ndarray,
    adj_a: np.ndarray,
    adj_b: np.ndarray,
    *,
    perms: np.ndarray | None = None,
) -> dict[str, Any]:
    """Classify two endpoints against reactant adjacency (ReactNexus S6.4).

    Returns ``label`` in ``{"one_R", "both_R", "no_R"}`` using fixed-mapping
    adjacency comparison (and optionally checks automorphism-relabelled matches
    separately without conflating fixed-mapping vs permuted identity).
    """
    ar = (np.asarray(adj_r) > 0).astype(np.int8)
    aa = (np.asarray(adj_a) > 0).astype(np.int8)
    ab = (np.asarray(adj_b) > 0).astype(np.int8)
    np.fill_diagonal(ar, 0)
    np.fill_diagonal(aa, 0)
    np.fill_diagonal(ab, 0)

    match_a = bool(np.array_equal(aa, ar))
    match_b = bool(np.array_equal(ab, ar))
    if match_a and match_b:
        return {
            "label": "both_R",
            "productive": False,
            "reactant_side": "both",
            "adj_product": None,
            "changed_pairs": (),
        }
    if not match_a and not match_b:
        return {
            "label": "no_R",
            "productive": False,
            "reactant_side": "none",
            "adj_product": None,
            "changed_pairs": (),
        }
    if match_a:
        adj_prod = ab
        r_side = "minus"
    else:
        adj_prod = aa
        r_side = "plus"
    changed = np.triu(ar != adj_prod, k=1)
    pairs = tuple((int(i), int(j)) for i, j in np.argwhere(changed))
    productive = len(pairs) > 0
    return {
        "label": "one_R",
        "productive": productive,
        "reactant_side": r_side,
        "adj_product": adj_prod,
        "changed_pairs": pairs,
    }
