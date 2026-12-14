"""Reactant graph featurization, harmonic prior, and Kabsch alignment.

Implements the single-ended reactant representation and harmonic spring prior
described in ReactNexus (arXiv:2610.38236, Supplementary Sections S2.3–S2.5)
while preserving explicit charge, spin multiplicity, and strict CHNOS scope.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np
import torch
from torch import Tensor

ELEMENT_TO_INDEX: dict[int, int] = {1: 1, 6: 2, 7: 3, 8: 4, 16: 5}  # 0 = padding
INDEX_TO_ATOMIC_NUM: dict[int, int] = {v: k for k, v in ELEMENT_TO_INDEX.items()}
INDEX_TO_SYMBOL: dict[int, str] = {1: "H", 2: "C", 3: "N", 4: "O", 5: "S"}
ATOMIC_NUM_TO_SYMBOL: dict[int, str] = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}
VALENCE_ELECTRONS: dict[int, int] = {1: 1, 6: 4, 7: 5, 8: 6, 16: 6}
MAX_COVALENT_VALENCE: dict[int, int] = {1: 1, 6: 4, 7: 4, 8: 2, 16: 6}
# Standard Cordero (2008) covalent radii in Angstroms (for graph perception).
COVALENT_RADII: dict[int, float] = {
    1: 0.31,
    5: 0.84,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    14: 1.11,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
}

N_ELEMENT_TYPES: int = 6  # 0=pad, 1=H, 2=C, 3=N, 4=O, 5=S
MAX_GRAPH_DIST: int = 8   # 0..8, 9 = disconnected / padded
N_GRAPH_DIST_BINS: int = MAX_GRAPH_DIST + 2
ATOM_TOPO_DIM: int = 16


def remove_masked_com(x: Tensor, atom_mask: Tensor) -> Tensor:
    """Project coordinates onto the zero-centroid subspace over active atoms."""
    m = atom_mask.to(x.dtype)[..., None]
    count = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / count
    return (x - mean) * m


def pair_geometry(x: Tensor, atom_mask: Tensor, eps: float = 1.0e-8) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return displacement r_ij = x_i - x_j, distance d_ij, unit vector u_ij, and off-diag pair mask."""
    n = x.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=x.device)[None]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :] & (~eye)
    diff = x[:, :, None, :] - x[:, None, :, :]
    dist_sq = (diff * diff).sum(dim=-1)
    dist = torch.sqrt(dist_sq + eps)
    inv_dist = torch.where(pair_mask, 1.0 / dist, torch.zeros_like(dist))
    unit = diff * inv_dist[..., None]
    dist = torch.where(pair_mask, dist, torch.zeros_like(dist))
    return diff, dist, unit, pair_mask


def shortest_path_distances(adj: np.ndarray, max_dist: int = MAX_GRAPH_DIST) -> np.ndarray:
    """Compute all-pairs shortest topological path length clipped to ``max_dist``.

    Disconnected atom pairs receive ``max_dist + 1``.
    """
    n = int(adj.shape[0])
    dist = np.full((n, n), max_dist + 1, dtype=np.int64)
    neighbors = [np.flatnonzero(adj[i] > 0).tolist() for i in range(n)]
    for src in range(n):
        dist[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = int(dist[src, u])
            if du >= max_dist:
                continue
            for v in neighbors[u]:
                if dist[src, v] > du + 1:
                    dist[src, v] = du + 1
                    q.append(v)
    return dist


def smallest_ring_sizes(adj: np.ndarray, max_ring: int = 8) -> np.ndarray:
    """Return smallest cycle length containing each atom (0 if acyclic)."""
    n = int(adj.shape[0])
    neighbors = [np.flatnonzero(adj[i] > 0).tolist() for i in range(n)]
    sizes = np.zeros(n, dtype=np.int64)
    for src in range(n):
        best = max_ring + 1
        for first in neighbors[src]:
            # Shortest path from `first` back to `src` without edge (src, first).
            visited = {first: 1}
            q: deque[int] = deque([first])
            while q:
                u = q.popleft()
                du = visited[u]
                if du + 1 >= best:
                    continue
                for v in neighbors[u]:
                    if u == first and v == src:
                        continue
                    if v == src:
                        best = min(best, du + 1)
                        break
                    if v not in visited and du + 1 < best:
                        visited[v] = du + 1
                        q.append(v)
        sizes[src] = best if best <= max_ring else 0
    return sizes


def compute_atom_topo_features(
    z: np.ndarray,
    b_r: np.ndarray,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> np.ndarray:
    """Compute 16-dim reactant-only topological and electronic features per atom.

    Uses strictly reactant-side atomic numbers, BE matrix ``b_r``, and declared
    ``(charge, multiplicity)`` — never products, TS geometries, or energies.
    """
    n = len(z)
    b = np.asarray(b_r, dtype=np.float32)
    off = b.copy()
    np.fill_diagonal(off, 0.0)
    adj = (off > 0.5).astype(np.int64)
    ring_sz = smallest_ring_sizes(adj, max_ring=8)
    is_h = (np.asarray(z) == 1).astype(np.float32)

    feats = np.zeros((n, ATOM_TOPO_DIM), dtype=np.float32)
    for i in range(n):
        zi = int(z[i])
        deg = float(adj[i].sum())
        bond_order_sum = float(off[i].sum())
        lone = float(b[i, i])
        val_e = float(VALENCE_ELECTRONS.get(zi, 4))
        formal_q = val_e - (bond_order_sum + lone)
        attached_h = float((adj[i] * is_h).sum())
        has_double = 1.0 if np.any(np.isclose(off[i], 2.0, atol=0.3)) else 0.0
        has_triple = 1.0 if np.any(np.isclose(off[i], 3.0, atol=0.3)) else 0.0
        rs = int(ring_sz[i])
        feats[i, 0] = deg / 4.0
        feats[i, 1] = bond_order_sum / 4.0
        feats[i, 2] = lone / 6.0
        feats[i, 3] = formal_q / 2.0
        feats[i, 4] = attached_h / 4.0
        feats[i, 5] = has_double
        feats[i, 6] = has_triple
        feats[i, 7] = 1.0 if rs > 0 else 0.0
        feats[i, 8] = 1.0 if rs == 3 else 0.0
        feats[i, 9] = 1.0 if rs == 4 else 0.0
        feats[i, 10] = 1.0 if rs == 5 else 0.0
        feats[i, 11] = 1.0 if rs == 6 else 0.0
        feats[i, 12] = 1.0 if rs >= 7 else 0.0
        feats[i, 13] = 1.0 if zi > 1 else 0.0  # heavy-atom flag
        feats[i, 14] = float(charge) / 2.0
        feats[i, 15] = float(multiplicity - 1) / 2.0
    return feats


def compute_harmonic_factor_numpy(
    b_r: np.ndarray,
    *,
    r_bond: float = 1.5,
    r_pair: float = 20.0,
    normalize_rms: bool = False,
) -> np.ndarray:
    """Precompute symmetric [N, N] matrix ``M = L^{-1/2}`` on the zero-centroid subspace.

    For ``eps ~ N(0, I_{N x 3})``, ``M @ eps`` is an exact centered sample from
    ReactNexus Eq. S1–S2 harmonic prior ``N(0, L^+)`` (or unit-RMS normalized
    when ``normalize_rms=True``).
    """
    b = np.asarray(b_r, dtype=np.float64)
    n = int(b.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    adj = (b > 0.5).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    deg = adj.sum(axis=1)
    l_bond = np.diag(deg) - adj
    l_complete = float(n) * np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64)
    kappa_b = 3.0 / (r_bond * r_bond)
    kappa_p = 6.0 / (float(n) * r_pair * r_pair)
    lap = kappa_b * l_bond + kappa_p * l_complete
    eigvals, eigvecs = np.linalg.eigh(lap)
    pos = eigvals > 1.0e-10
    inv_sqrt = np.where(pos, 1.0 / np.sqrt(np.maximum(eigvals, 1.0e-10)), 0.0)
    factor = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    if normalize_rms:
        expected_var = float((inv_sqrt * inv_sqrt).sum()) / float(n)
        factor = factor / math.sqrt(max(expected_var, 1.0e-10))
    return factor.astype(np.float32)


def harmonic_prior_sample(
    b_r: Tensor,
    atom_mask: Tensor,
    *,
    r_bond: float = 1.5,
    r_pair: float = 20.0,
    normalize_rms: bool = False,
    harm_factor: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample centered coordinates from ReactNexus harmonic spring prior (Eq. S1–S2).

    ``L = kappa_b * L_bond + kappa_p * L_K``, where ``kappa_b = 3 / r_bond^2``
    and ``kappa_p = 6 / (n * r_pair^2)``. Each active system is sampled from
    ``N(0, L^+)`` in the zero-centroid subspace.

    When ``harm_factor`` ``[B, N, N]`` is supplied (precomputed ``L^{-1/2}``),
    sampling executes in a single batched GPU matrix multiply without per-item
    eigendecomposition.
    """
    bsz, max_n = atom_mask.shape
    device = b_r.device
    dtype = b_r.dtype
    if harm_factor is not None:
        eps = torch.randn((bsz, max_n, 3), generator=generator, device=device, dtype=dtype)
        eps = eps * atom_mask.to(dtype)[..., None]
        sample = torch.bmm(harm_factor.to(dtype), eps)
        return remove_masked_com(sample, atom_mask)

    out = torch.zeros((bsz, max_n, 3), device=device, dtype=dtype)
    eps_std = torch.randn((bsz, max_n, 3), generator=generator, device=device, dtype=torch.float64)
    kappa_b = 3.0 / (r_bond * r_bond)

    for k in range(bsz):
        n = int(atom_mask[k].sum().item())
        if n <= 1:
            continue
        adj = (b_r[k, :n, :n] > 0.5).to(torch.float64)
        adj = adj - torch.diag(torch.diag(adj))
        deg = adj.sum(dim=1)
        l_bond = torch.diag(deg) - adj
        ones = torch.ones((n, n), device=device, dtype=torch.float64)
        l_complete = float(n) * torch.eye(n, device=device, dtype=torch.float64) - ones
        kappa_p = 6.0 / (float(n) * r_pair * r_pair)
        lap = kappa_b * l_bond + kappa_p * l_complete
        eigvals, eigvecs = torch.linalg.eigh(lap)
        pos = eigvals > 1.0e-10
        inv_sqrt = torch.where(pos, eigvals.clamp_min(1.0e-10).rsqrt(), torch.zeros_like(eigvals))
        z_k = eps_std[k, :n]
        sample = eigvecs @ (inv_sqrt[:, None] * (eigvecs.T @ z_k))
        sample = sample - sample.mean(dim=0, keepdim=True)
        if normalize_rms:
            expected_var = (inv_sqrt * inv_sqrt).sum() / float(n)
            sample = sample * expected_var.clamp_min(1.0e-10).rsqrt()
        out[k, :n] = sample.to(dtype)
    return out


def kabsch_align_torch(mobile: Tensor, target: Tensor, atom_mask: Tensor) -> Tensor:
    """Superimpose ``mobile`` onto ``target`` via proper SO(3) Kabsch alignment.

    Inputs have shape ``[B, N, 3]`` and boolean ``atom_mask`` ``[B, N]``.
    Returns centered aligned ``mobile`` with ``det(R) = +1`` (no reflections).
    """
    m_c = remove_masked_com(mobile, atom_mask).to(torch.float64)
    t_c = remove_masked_com(target, atom_mask).to(torch.float64)
    h = torch.einsum("bni,bnj->bij", m_c, t_c)
    u, _, vh = torch.linalg.svd(h)
    v = vh.transpose(-1, -2)
    ut = u.transpose(-1, -2)
    det = torch.det(v @ ut)
    sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    diag = torch.ones((mobile.shape[0], 3), device=mobile.device, dtype=torch.float64)
    diag[:, 2] = sign
    rot = v @ (diag[:, :, None] * ut)
    aligned = torch.einsum("bni,bji->bnj", m_c, rot)
    return remove_masked_com(aligned.to(mobile.dtype), atom_mask)


def perceive_connectivity_graph(
    z: np.ndarray,
    coords_angstrom: np.ndarray,
    *,
    scale: float = 1.2,
    hh_scale: float = 1.5,
) -> np.ndarray:
    """Perceive symmetric binary bond adjacency from 3D coordinates (ReactNexus S3.5).

    Atoms ``i, j`` are bonded when ``d_ij < scale * (r_i + r_j)`` (``hh_scale`` for H–H).
    Over-coordinated atoms have their longest incident bonds pruned iteratively.
    """
    z_arr = np.asarray(z, dtype=np.int64)
    x = np.asarray(coords_angstrom, dtype=np.float64)
    n = len(z_arr)
    if x.shape != (n, 3) or not np.isfinite(x).all():
        raise ValueError("coords_angstrom must be finite [N, 3] matching z")
    radii = np.array([COVALENT_RADII.get(int(a), 0.77) for a in z_arr], dtype=np.float64)
    max_val = np.array([MAX_COVALENT_VALENCE.get(int(a), 4) for a in z_arr], dtype=np.int64)
    diff = x[:, None, :] - x[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    r_sum = radii[:, None] + radii[None, :]
    is_hh = (z_arr[:, None] == 1) & (z_arr[None, :] == 1)
    cutoff = np.where(is_hh, hh_scale * r_sum, scale * r_sum)
    adj = (dist < cutoff) & (~np.eye(n, dtype=bool))

    # Prune longest bonds of over-coordinated atoms (ReactNexus S3.5 / YARP rule).
    while True:
        deg = adj.sum(axis=1)
        over = np.flatnonzero(deg > max_val)
        if len(over) == 0:
            break
        # Find the single longest bond incident to any over-coordinated atom.
        best_pair: tuple[int, int] | None = None
        best_dist = -1.0
        for i in over:
            for j in np.flatnonzero(adj[i]):
                if dist[i, j] > best_dist:
                    best_dist = float(dist[i, j])
                    best_pair = (int(i), int(j))
        if best_pair is None:
            break
        i, j = best_pair
        adj[i, j] = False
        adj[j, i] = False
    return adj.astype(np.int8)
