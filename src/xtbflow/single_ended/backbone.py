"""SE(3)-equivariant scalar-vector-pair trunk for single-ended reaction models.

Extends PaiNN-style scalar-vector message passing with:
1. Residual symmetric pairwise/edge updates across layers (capturing multi-bond
   concerted rearrangements such as H-transfers and ring openings).
2. Reactant topological features, shortest-path graph-distance embeddings, and
   explicit (charge, multiplicity) conditioning (ReactNexus S2.3).
3. Support for both conformer-conditioned (3D x_r) and graph-only (ReactNexus
   S2.4 harmonic-prior) single-ended modes, as well as TS-only trajectory
   simulation (ReactNexus S3.2).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .graph_features import (
    ATOM_TOPO_DIM,
    N_ELEMENT_TYPES,
    N_GRAPH_DIST_BINS,
    pair_geometry,
)

UPDATE_VEC_EPS: float = 1.0e-6


def gaussian_rbf(d: Tensor, n: int, r_max: float) -> Tensor:
    centers = torch.linspace(0.0, r_max, n, device=d.device, dtype=d.dtype)
    width = r_max / max(1, n - 1)
    return torch.exp(-(((d[..., None] - centers) / width) ** 2))


def cosine_envelope(d: Tensor, r_cut: float) -> Tensor:
    env = 0.5 * (torch.cos(math.pi * d.clamp(max=r_cut) / r_cut) + 1.0)
    return env * (d < r_cut).to(d.dtype)


class FourierScalarEmbedding(nn.Module):
    """Log-spaced or linear Fourier features for flow time t or path coord tau."""

    def __init__(self, dim: int, n_freq: int = 16, *, log_spaced: bool = False, max_freq: float = 64.0) -> None:
        super().__init__()
        if log_spaced:
            freq = torch.logspace(0.0, math.log10(max_freq), n_freq, dtype=torch.float32) * math.pi
        else:
            freq = torch.arange(1, n_freq + 1, dtype=torch.float32) * math.pi
        self.register_buffer("freq", freq)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        arg = t[:, None] * self.freq[None, :]
        return self.mlp(torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1))


class EquivariantPairLayer(nn.Module):
    """Stabilized PaiNN scalar-vector layer with optional symmetric pair update."""

    def __init__(self, fs: int, fv: int, fe: int, *, update_edges: bool = True) -> None:
        super().__init__()
        self.fs = fs
        self.fv = fv
        self.fe = fe
        self.update_edges = update_edges

        self.norm = nn.LayerNorm(fs)
        self.time = nn.Linear(fs, fs)
        self.phi = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, fs + 2 * fv))
        self.filter = nn.Linear(fe, fs + 2 * fv)
        self.U = nn.Linear(fv, fv, bias=False)
        self.V = nn.Linear(fv, fv, bias=False)
        self.update = nn.Sequential(nn.Linear(fs + fv, fs), nn.SiLU(), nn.Linear(fs, fv + 2 * fs))
        self.inner_to_s = nn.Linear(fv, fs)

        if update_edges:
            self.edge_norm = nn.LayerNorm(fe)
            self.edge_update = nn.Sequential(
                nn.Linear(fe + 2 * fs + fv, fe),
                nn.SiLU(),
                nn.Linear(fe, fe),
            )
        else:
            self.edge_norm = None
            self.edge_update = None

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        edge: Tensor,
        unit: Tensor,
        env: Tensor,
        pair_mask: Tensor,
        atom_mask: Tensor,
        t_emb: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        fs, fv = self.fs, self.fv
        h = self.norm(s) + self.time(t_emb)[:, None, :]
        w = self.filter(edge) * (env * pair_mask.to(env.dtype))[..., None]
        x = self.phi(h)[:, None, :, :] * w
        scale = pair_mask.sum(dim=2).clamp_min(1).to(s.dtype).rsqrt()[..., None]
        ds, dvv, dvr = torch.split(x, [fs, fv, fv], dim=-1)
        s = s + ds.sum(dim=2) * scale
        dv = (v[:, None, :, :, :] * dvv[:, :, :, None, :]).sum(dim=2) + (
            unit[..., None] * dvr[:, :, :, None, :]
        ).sum(dim=2)
        v = v + dv * scale[..., None]

        # Parameter-free rotation-invariant stabilization (prevents vector blowup on large H shifts).
        s_hat = F.layer_norm(s, (fs,))
        v_hat = v * torch.rsqrt(v.square().sum(dim=2).mean(dim=-1) + UPDATE_VEC_EPS)[..., None, None]
        uv, vv = self.U(v_hat), self.V(v_hat)
        vv_norm = torch.sqrt(vv.square().sum(dim=2) + 1.0e-8)
        a = self.update(torch.cat([s_hat, vv_norm], dim=-1))
        a_vv, a_sv, a_ss = torch.split(a, [fv, fs, fs], dim=-1)
        s = s + a_ss + a_sv * self.inner_to_s((uv * vv).sum(dim=2))
        v = v + a_vv[:, :, None, :] * uv

        m = atom_mask.to(s.dtype)
        s = s * m[..., None]
        v = v * m[..., None, None]

        if self.update_edges and self.edge_norm is not None and self.edge_update is not None:
            s_e = F.layer_norm(s, (fs,))
            v_e = v * torch.rsqrt(v.square().sum(dim=2).mean(dim=-1) + UPDATE_VEC_EPS)[..., None, None]
            si = s_e[:, :, None, :]
            sj = s_e[:, None, :, :]
            # Symmetric SE(3)-invariant inner product <v_i, v_j>
            vv_pair = (v_e[:, :, None, :, :] * v_e[:, None, :, :, :]).sum(dim=3)
            e_in = torch.cat([self.edge_norm(edge), si + sj, si * sj, vv_pair], dim=-1)
            de = self.edge_update(e_in)
            de = 0.5 * (de + de.transpose(1, 2))
            edge = (edge + de) * pair_mask[..., None].to(edge.dtype)
        return s, v, edge


class EquivariantPairTrunk(nn.Module):
    """Shared SE(3)-equivariant trunk for single-ended Sampler and Simulator."""

    def __init__(
        self,
        *,
        scalar_dim: int = 160,
        vector_dim: int = 40,
        edge_dim: int = 80,
        n_layers: int = 6,
        n_rbf: int = 32,
        n_rbf_reactant: int = 16,
        r_cut: float = 10.0,
        condition_on_x_r: bool = True,
        condition_on_be: bool = True,
        use_topo_features: bool = True,
        use_pair_updates: bool = True,
        log_time_freq: bool = False,
        n_time_freq: int = 16,
    ) -> None:
        super().__init__()
        self.n_rbf = n_rbf
        self.n_rbf_r = n_rbf_reactant
        self.r_cut = r_cut
        self.condition_on_x_r = condition_on_x_r
        self.condition_on_be = condition_on_be
        self.use_topo_features = use_topo_features

        self.embed = nn.Embedding(N_ELEMENT_TYPES, scalar_dim)
        self.time = FourierScalarEmbedding(scalar_dim, n_freq=n_time_freq, log_spaced=log_time_freq)
        self.elec_mlp = nn.Sequential(nn.Linear(2, scalar_dim), nn.SiLU(), nn.Linear(scalar_dim, scalar_dim))

        if condition_on_be:
            self.node_b = nn.Linear(3, scalar_dim)
        else:
            self.node_b = None

        if use_topo_features:
            self.topo_mlp = nn.Sequential(
                nn.Linear(ATOM_TOPO_DIM, scalar_dim), nn.SiLU(), nn.Linear(scalar_dim, scalar_dim)
            )
            self.spd_embed = nn.Embedding(N_GRAPH_DIST_BINS, edge_dim)
        else:
            self.topo_mlp = None
            self.spd_embed = None

        if condition_on_x_r:
            self.disp = nn.Linear(1, vector_dim, bias=False)
        else:
            self.disp = None

        edge_in_dim = n_rbf
        if condition_on_x_r:
            edge_in_dim += n_rbf_reactant
        if condition_on_be:
            edge_in_dim += 4
        if use_topo_features:
            edge_in_dim += edge_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.layers = nn.ModuleList(
            EquivariantPairLayer(scalar_dim, vector_dim, edge_dim, update_edges=use_pair_updates)
            for _ in range(n_layers)
        )

    def forward(
        self,
        z: Tensor,
        atom_mask: Tensor,
        x_cur: Tensor,
        t: Tensor,
        *,
        x_r: Tensor | None = None,
        b_cur: Tensor | None = None,
        b_r: Tensor | None = None,
        atom_topo: Tensor | None = None,
        spd: Tensor | None = None,
        charge: Tensor | None = None,
        multiplicity: Tensor | None = None,
    ) -> dict[str, Tensor]:
        bsz, n = z.shape
        device = z.device
        dtype = x_cur.dtype
        _, d_cur, unit, pair_mask = pair_geometry(x_cur, atom_mask)
        eye = torch.eye(n, dtype=torch.bool, device=device)[None]
        off = (~eye).to(dtype)

        edge_parts: list[Tensor] = [gaussian_rbf(d_cur, self.n_rbf, self.r_cut)]
        if self.condition_on_x_r:
            if x_r is None:
                raise ValueError("condition_on_x_r=True requires reactant coordinates x_r")
            _, d_r, _, _ = pair_geometry(x_r, atom_mask)
            edge_parts.append(gaussian_rbf(d_r, self.n_rbf_r, self.r_cut))

        if self.condition_on_be:
            if b_cur is None or b_r is None:
                raise ValueError("condition_on_be=True requires b_cur and b_r")
            db = b_cur - b_r
            edge_parts.extend([
                (b_cur * off)[..., None] / 3.0,
                (b_r * off)[..., None] / 3.0,
                (db * off)[..., None] / 3.0,
                ((b_r > 0.5) & (~eye)).to(dtype)[..., None],
            ])

        if self.use_topo_features and self.spd_embed is not None:
            if spd is None:
                raise ValueError("use_topo_features=True requires shortest-path matrix spd")
            edge_parts.append(self.spd_embed(spd.clamp(0, N_GRAPH_DIST_BINS - 1)))

        edge = self.edge_mlp(torch.cat(edge_parts, dim=-1)) * pair_mask[..., None].to(dtype)
        edge = 0.5 * (edge + edge.transpose(1, 2))

        t_emb = self.time(t)
        q_t = torch.zeros(bsz, device=device, dtype=dtype) if charge is None else charge.to(dtype)
        m_t = torch.ones(bsz, device=device, dtype=dtype) if multiplicity is None else multiplicity.to(dtype)
        elec_emb = self.elec_mlp(torch.stack([q_t / 2.0, (m_t - 1.0) / 2.0], dim=-1))

        s = self.embed(z) + t_emb[:, None, :] + elec_emb[:, None, :]
        if self.condition_on_be and self.node_b is not None and b_cur is not None and b_r is not None:
            db = b_cur - b_r
            node_b = torch.stack(
                [torch.diagonal(b_cur, dim1=1, dim2=2), torch.diagonal(b_r, dim1=1, dim2=2), torch.diagonal(db, dim1=1, dim2=2)],
                dim=-1,
            ) / 4.0
            s = s + self.node_b(node_b)
        if self.use_topo_features and self.topo_mlp is not None:
            if atom_topo is None:
                raise ValueError("use_topo_features=True requires atom_topo")
            s = s + self.topo_mlp(atom_topo.to(dtype))

        mask = atom_mask.to(dtype)
        s = s * mask[..., None]
        if self.condition_on_x_r and self.disp is not None and x_r is not None:
            disp = (x_cur - x_r) * mask[..., None]
            v = disp[..., None] * self.disp.weight.view(1, 1, 1, -1)
        else:
            v = torch.zeros((bsz, n, 3, self.layers[0].fv), device=device, dtype=dtype)

        env = cosine_envelope(d_cur, self.r_cut)
        for layer in self.layers:
            s, v, edge = layer(s, v, edge, unit, env, pair_mask, atom_mask, t_emb)
        return {"s": s, "v": v, "edge": edge, "pair_mask": pair_mask}
