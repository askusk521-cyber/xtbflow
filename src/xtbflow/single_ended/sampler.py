"""Single-ended conserved BE + 3D TS flow-matching sampler (NexusConservedFlow).

Combines xtbflow's exact mass/charge/electron-conserving BE flow matching and
SE(3)-equivariant geometry flow with Deep Principle's ReactNexus (arXiv:2610.38236)
single-ended generative improvements:
- Clean-target (X1, B1) prediction with exact conservation projection and
  ReactNexus Eq. S4–S5 clipped velocity time weighting w(t) = [1 - min(t, t_c)]^-2.
- Noise-smoothed flow paths (Eq. S3) for Euler rollout stability.
- Harmonic spring prior on the reactant graph (Eq. S1–S2) and Kabsch optimal
  transport alignment (Algorithm S1), supporting both 3D-reactant-conditioned
  and reactant-graph-only inference.
- Late-time interatomic distance loss (Eq. S8) to sharpen reactive TS bonds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from xtbflow.models.conserved_be import pack_be
from xtbflow.models.event_decoder import DecodeError, decode_endpoint

from .backbone import EquivariantPairTrunk
from .graph_features import (
    INDEX_TO_SYMBOL,
    harmonic_prior_sample,
    kabsch_align_torch,
    pair_geometry,
    remove_masked_com,
)

FORBIDDEN_INFERENCE_KEYS = frozenset({"x_ts", "x_p", "b_p"})
REACTANT_VIEW_KEYS = (
    "z",
    "atom_mask",
    "x_r",
    "b_r",
    "atom_topo",
    "spd",
    "harm_factor_raw",
    "harm_factor_norm",
    "charge",
    "multiplicity",
    "index",
)


@dataclass(frozen=True)
class SamplerConfig:
    scalar_dim: int = 160
    vector_dim: int = 40
    edge_dim: int = 80
    n_layers: int = 6
    n_rbf: int = 32
    n_rbf_reactant: int = 16
    r_cut: float = 10.0
    parameterization: str = "x1"          # "x1" (ReactNexus S2.5) or "velocity" (M0)
    prior_type: str = "harmonic_around_xr"  # "isotropic_around_xr" | "harmonic_around_xr" | "graph_harmonic"
    condition_on_x_r: bool = True
    use_topo_features: bool = True
    use_pair_updates: bool = True
    sigma_b: float = 0.5
    sigma_x: float = 0.5
    smoothing_sigma_x: float = 0.20       # ReactNexus Eq. S3 smoothing noise (Angstrom)
    smoothing_sigma_b: float = 0.05       # Small smoothing noise in conserved BE subspace
    r_bond: float = 1.5
    r_pair: float = 20.0
    kabsch_align_prior: bool = False      # True for graph_harmonic (ReactNexus Alg. S1)
    use_time_weight: bool = True
    time_weight_clip: float = 0.9
    geometry_loss_weight: float = 1.5
    distance_loss_weight: float = 2.0     # Applied with t^2 schedule on predicted X1
    predict_event: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SamplerConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def active_pairs(atom_mask: Tensor) -> Tensor:
    return atom_mask[:, :, None] & atom_mask[:, None, :]


def project_conserved(v: Tensor, atom_mask: Tensor) -> Tensor:
    """Orthogonal projection onto {sum_{i,j in active} v_ij = 0} preserving symmetry."""
    m = active_pairs(atom_mask).to(v.dtype)
    v = 0.5 * (v + v.transpose(1, 2)) * m
    count = m.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return (v - v.sum(dim=(1, 2), keepdim=True) / count) * m


def symmetric_conserved_noise(atom_mask: Tensor, generator: torch.Generator | None = None) -> Tensor:
    bsz, n = atom_mask.shape
    g = torch.randn((bsz, n, n), generator=generator, device=atom_mask.device)
    eps = (g + g.transpose(1, 2)) / math.sqrt(2.0)
    eye = torch.eye(n, dtype=torch.bool, device=atom_mask.device)[None]
    eps = torch.where(eye, g, eps)
    return project_conserved(eps, atom_mask)


def isotropic_geometry_noise(atom_mask: Tensor, generator: torch.Generator | None = None) -> Tensor:
    bsz, n = atom_mask.shape
    eps = torch.randn((bsz, n, 3), generator=generator, device=atom_mask.device)
    return remove_masked_com(eps, atom_mask)


class ConservedEventHead(nn.Module):
    def __init__(self, fs: int, fv: int, fe: int) -> None:
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(2 * fs + fe + fv, fs),
            nn.SiLU(),
            nn.Linear(fs, fs),
            nn.SiLU(),
            nn.Linear(fs, 1),
        )
        self.diag = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, 1))

    def forward(self, s: Tensor, v: Tensor, edge: Tensor, pair_mask: Tensor, atom_mask: Tensor) -> Tensor:
        si, sj = s[:, :, None, :], s[:, None, :, :]
        vv = (v[:, :, None, :, :] * v[:, None, :, :, :]).sum(dim=3)
        feat = torch.cat([si + sj, si * sj, edge, vv], dim=-1)
        off = self.pair(feat).squeeze(-1)
        off = 0.5 * (off + off.transpose(1, 2)) * pair_mask.to(off.dtype)
        dg = self.diag(s).squeeze(-1) * atom_mask.to(s.dtype)
        return project_conserved(off + torch.diag_embed(dg), atom_mask)


class EquivariantGeometryHead(nn.Module):
    def __init__(self, fs: int, fv: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, fv))
        self.out = nn.Linear(fv, 1, bias=False)

    def forward(self, s: Tensor, v: Tensor, atom_mask: Tensor) -> Tensor:
        vec = self.out(v * self.gate(s)[:, :, None, :]).squeeze(-1)
        return remove_masked_com(vec, atom_mask)


class NexusConservedFlow(nn.Module):
    """Single-ended SE(3)-equivariant TS + conserved-BE flow model."""

    def __init__(self, config: SamplerConfig) -> None:
        super().__init__()
        if config.parameterization not in {"x1", "velocity"}:
            raise ValueError(f"Unsupported parameterization: {config.parameterization}")
        if config.prior_type not in {"isotropic_around_xr", "harmonic_around_xr", "graph_harmonic"}:
            raise ValueError(f"Unsupported prior_type: {config.prior_type}")
        if config.prior_type == "graph_harmonic" and config.condition_on_x_r:
            raise ValueError("graph_harmonic mode must set condition_on_x_r=False")
        self.config = config
        self.trunk = EquivariantPairTrunk(
            scalar_dim=config.scalar_dim,
            vector_dim=config.vector_dim,
            edge_dim=config.edge_dim,
            n_layers=config.n_layers,
            n_rbf=config.n_rbf,
            n_rbf_reactant=config.n_rbf_reactant,
            r_cut=config.r_cut,
            condition_on_x_r=config.condition_on_x_r,
            condition_on_be=config.predict_event,
            use_topo_features=config.use_topo_features,
            use_pair_updates=config.use_pair_updates,
        )
        self.event_head = (
            ConservedEventHead(config.scalar_dim, config.vector_dim, config.edge_dim)
            if config.predict_event
            else None
        )
        self.geometry_head = EquivariantGeometryHead(config.scalar_dim, config.vector_dim)

    def forward(
        self,
        z: Tensor,
        atom_mask: Tensor,
        x_cur: Tensor,
        b_cur: Tensor,
        b_r: Tensor,
        t: Tensor,
        *,
        x_r: Tensor | None = None,
        atom_topo: Tensor | None = None,
        spd: Tensor | None = None,
        charge: Tensor | None = None,
        multiplicity: Tensor | None = None,
    ) -> dict[str, Tensor]:
        h = self.trunk(
            z,
            atom_mask,
            x_cur,
            t,
            x_r=x_r if self.config.condition_on_x_r else None,
            b_cur=b_cur if self.config.predict_event else None,
            b_r=b_r if self.config.predict_event else None,
            atom_topo=atom_topo if self.config.use_topo_features else None,
            spd=spd if self.config.use_topo_features else None,
            charge=charge,
            multiplicity=multiplicity,
        )
        dx = self.geometry_head(h["s"], h["v"], atom_mask)
        out: dict[str, Tensor] = {}
        if self.config.parameterization == "x1":
            # Residual SE(3)-equivariant clean-target prediction D_theta(X_t, t) ~ X_1
            out["x_pred"] = remove_masked_com(x_cur + dx, atom_mask)
            if self.event_head is not None:
                db = self.event_head(h["s"], h["v"], h["edge"], h["pair_mask"], atom_mask)
                # Exact conservation: sum_ij (b_r + db) == sum_ij b_r
                out["b_pred"] = (b_r + db) * active_pairs(atom_mask).to(b_r.dtype)
        else:
            out["x_vel"] = dx
            if self.event_head is not None:
                out["b_vel"] = self.event_head(h["s"], h["v"], h["edge"], h["pair_mask"], atom_mask)
        return out


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def draw_prior_state(
    cfg: SamplerConfig,
    b_r: Tensor,
    atom_mask: Tensor,
    *,
    x_r: Tensor | None = None,
    harm_factor_raw: Tensor | None = None,
    harm_factor_norm: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw initial (x_0, b_0) from the configured single-ended prior."""
    b0 = b_r + cfg.sigma_b * symmetric_conserved_noise(atom_mask, generator)
    use_default_r = (abs(cfg.r_bond - 1.5) < 1e-6) and (abs(cfg.r_pair - 20.0) < 1e-6)
    if cfg.prior_type == "isotropic_around_xr":
        if x_r is None:
            raise ValueError("isotropic_around_xr requires x_r")
        x0 = remove_masked_com(x_r + cfg.sigma_x * isotropic_geometry_noise(atom_mask, generator), atom_mask)
    elif cfg.prior_type == "harmonic_around_xr":
        if x_r is None:
            raise ValueError("harmonic_around_xr requires x_r")
        eps_h = harmonic_prior_sample(
            b_r,
            atom_mask,
            r_bond=cfg.r_bond,
            r_pair=cfg.r_pair,
            normalize_rms=True,
            harm_factor=harm_factor_norm if use_default_r else None,
            generator=generator,
        )
        x0 = remove_masked_com(x_r + cfg.sigma_x * eps_h, atom_mask)
    elif cfg.prior_type == "graph_harmonic":
        x0 = harmonic_prior_sample(
            b_r,
            atom_mask,
            r_bond=cfg.r_bond,
            r_pair=cfg.r_pair,
            normalize_rms=False,
            harm_factor=harm_factor_raw if use_default_r else None,
            generator=generator,
        )
    else:
        raise ValueError(f"Unknown prior_type: {cfg.prior_type}")
    return x0, b0


def _time_weight(t: Tensor, cfg: SamplerConfig) -> Tensor:
    if not cfg.use_time_weight:
        return torch.ones_like(t)
    tc = float(cfg.time_weight_clip)
    raw = 1.0 / (1.0 - t.clamp(max=tc)).square()
    # Analytical expectation E_{t~U[0,1]}[raw] = tc/(1-tc) + (1-tc)/(1-tc)^2 = 1/(1-tc) + tc/(1-tc)
    # Wait: integral_0^tc (1-t)^-2 dt = tc/(1-tc); integral_tc^1 (1-tc)^-2 dt = 1/(1-tc).
    # Total expectation = (1 + tc) / (1 - tc) (= 19.0 for tc=0.9). Normalize to unit mean!
    expected = (1.0 + tc) / (1.0 - tc)
    return raw / expected


def compute_sampler_loss(
    model: NexusConservedFlow,
    batch: dict[str, Tensor],
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """One ReactNexus-style training step (Algorithm S1 + conserved BE)."""
    cfg = model.config
    mask = batch["atom_mask"]
    bsz = mask.shape[0]
    t = torch.rand(bsz, generator=generator, device=mask.device)

    x1 = remove_masked_com(batch["x_ts"], mask)
    b1 = batch["b_p"]
    x0, b0 = draw_prior_state(
        cfg,
        batch["b_r"],
        mask,
        x_r=batch["x_r"],
        harm_factor_raw=batch.get("harm_factor_raw"),
        harm_factor_norm=batch.get("harm_factor_norm"),
        generator=generator,
    )

    if cfg.kabsch_align_prior:
        x0 = kabsch_align_torch(x0, x1, mask)

    tt_x = t[:, None, None]
    tt_b = t[:, None, None]
    x_t = (1.0 - tt_x) * x0 + tt_x * x1
    b_t = (1.0 - tt_b) * b0 + tt_b * b1

    if cfg.parameterization == "x1":
        if cfg.smoothing_sigma_x > 0.0:
            x_t = x_t + cfg.smoothing_sigma_x * isotropic_geometry_noise(mask, generator)
        if cfg.smoothing_sigma_b > 0.0:
            b_t = b_t + cfg.smoothing_sigma_b * symmetric_conserved_noise(mask, generator)
    x_t = remove_masked_com(x_t, mask)

    out = model(
        batch["z"],
        mask,
        x_t,
        b_t,
        batch["b_r"],
        t,
        x_r=batch["x_r"] if cfg.condition_on_x_r else None,
        atom_topo=batch["atom_topo"] if cfg.use_topo_features else None,
        spd=batch["spd"] if cfg.use_topo_features else None,
        charge=batch["charge"],
        multiplicity=batch["multiplicity"],
    )

    w = _time_weight(t, cfg)
    m_atom = mask.to(x1.dtype)
    m_pair = active_pairs(mask).to(b1.dtype)
    losses: dict[str, Tensor] = {}

    if cfg.parameterization == "x1":
        # Per-sample coordinate MSE weighted by ReactNexus Eq. S5 w(t)
        per_x = ((out["x_pred"] - x1).square() * m_atom[..., None]).sum(dim=(1, 2)) / (
            3.0 * m_atom.sum(dim=1).clamp_min(1.0)
        )
        losses["geometry"] = (w * per_x).mean()

        if cfg.distance_loss_weight > 0.0:
            _, d_pred, _, pmask = pair_geometry(out["x_pred"], mask)
            _, d_true, _, _ = pair_geometry(x1, mask)
            pm = pmask.to(x1.dtype)
            # Smooth L1 interatomic distance error, gated by t^2 to preserve early multimodal flow
            pair_err = torch.sqrt((d_pred - d_true).square() + 1.0e-8) * pm
            per_dist = pair_err.sum(dim=(1, 2)) / pm.sum(dim=(1, 2)).clamp_min(1.0)
            losses["distance"] = ((t * t) * per_dist).mean()
        else:
            losses["distance"] = torch.zeros((), device=mask.device, dtype=x1.dtype)

        if "b_pred" in out:
            per_b = ((out["b_pred"] - b1).square() * m_pair).sum(dim=(1, 2)) / m_pair.sum(dim=(1, 2)).clamp_min(1.0)
            losses["event"] = (w * per_b).mean()
        else:
            losses["event"] = torch.zeros((), device=mask.device, dtype=x1.dtype)
    else:
        u_x = x1 - x0
        u_b = b1 - b0
        losses["geometry"] = ((out["x_vel"] - u_x).square() * m_atom[..., None]).sum() / (
            3.0 * m_atom.sum().clamp_min(1.0)
        )
        losses["distance"] = torch.zeros((), device=mask.device, dtype=x1.dtype)
        if "b_vel" in out:
            losses["event"] = ((out["b_vel"] - u_b).square() * m_pair).sum() / m_pair.sum().clamp_min(1.0)
        else:
            losses["event"] = torch.zeros((), device=mask.device, dtype=x1.dtype)

    losses["total"] = (
        losses["event"]
        + cfg.geometry_loss_weight * losses["geometry"]
        + cfg.distance_loss_weight * losses["distance"]
    )
    return losses


def reactant_only_view(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    """Strict input firewall: retain only reactant-side fields."""
    return {k: batch[k] for k in REACTANT_VIEW_KEYS if k in batch}


def decode_be_conserved(
    b: Tensor | np.ndarray,
    z_index: Tensor | np.ndarray,
    n: int,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Decode continuous [N, N] BE matrix to conserved integer Lewis state."""
    if isinstance(b, np.ndarray):
        bb = torch.from_numpy(b[:n, :n]).double()
    else:
        bb = b[:n, :n].detach().double().cpu()
    bb = 0.5 * (bb + bb.T)
    fallback = np.clip(np.rint(bb.numpy()), 0, 3)
    diag = np.clip(2 * np.rint(np.diag(bb.numpy()) / 2.0), 0, 8)
    np.fill_diagonal(fallback, diag)
    z_list = z_index[:n].tolist() if isinstance(z_index, Tensor) else list(z_index[:n])
    symbols = [INDEX_TO_SYMBOL[int(v)] for v in z_list]
    try:
        decoded = decode_endpoint(pack_be(bb), symbols, charge=charge, multiplicity=multiplicity)
    except (DecodeError, ValueError):
        return None, fallback.astype(np.int64)
    mat = np.array(decoded.state.be, dtype=np.int64)
    return mat, mat


@torch.no_grad()
def sample_single_ended(
    model: NexusConservedFlow,
    rv: dict[str, Tensor],
    *,
    n_samples: int,
    nfe: int = 50,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Generate ``n_samples`` TS + conserved-BE proposals per reactant (Algorithm S2).

    Enforces strict reactant-only input firewall (no product/TS fields permitted).
    """
    leaked = FORBIDDEN_INFERENCE_KEYS & set(rv)
    if leaked:
        raise ValueError(f"Forbidden target fields passed to sampler: {sorted(leaked)}")
    cfg = model.config
    rep = {k: v.repeat_interleave(n_samples, dim=0) for k, v in rv.items()}
    mask = rep["atom_mask"]
    bsz = mask.shape[0]
    x, b = draw_prior_state(
        cfg,
        rep["b_r"],
        mask,
        x_r=rep["x_r"] if cfg.condition_on_x_r else None,
        harm_factor_raw=rep.get("harm_factor_raw"),
        harm_factor_norm=rep.get("harm_factor_norm"),
        generator=generator,
    )
    dt = 1.0 / float(nfe)
    for k in range(nfe):
        t_val = k * dt
        t = torch.full((bsz,), t_val, device=mask.device, dtype=x.dtype)
        out = model(
            rep["z"],
            mask,
            x,
            b,
            rep["b_r"],
            t,
            x_r=rep["x_r"] if cfg.condition_on_x_r else None,
            atom_topo=rep["atom_topo"] if cfg.use_topo_features else None,
            spd=rep["spd"] if cfg.use_topo_features else None,
            charge=rep["charge"],
            multiplicity=rep["multiplicity"],
        )
        if cfg.parameterization == "x1":
            # Exact ReactNexus Eq. S6: step size 1/(K - k) toward predicted clean target;
            # final step (k = K - 1) lands directly on D_theta with zero residual noise.
            step_frac = 1.0 / float(nfe - k)
            x = remove_masked_com(x + step_frac * (out["x_pred"] - x), mask)
            if "b_pred" in out:
                b = b + step_frac * (out["b_pred"] - b)
        else:
            x = remove_masked_com(x + dt * out["x_vel"], mask)
            if "b_vel" in out:
                b = b + dt * out["b_vel"]
    return {"x": x, "b_raw": b, "rv": rep}
