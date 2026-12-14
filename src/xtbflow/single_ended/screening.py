"""Multi-stage TS candidate screening and representative selection (ReactNexus S6.1).

Implements:
1. Complete-linkage geometrical clustering on fixed-mapping heavy-atom Kabsch
   RMSD (cutoff 0.15 Å), retaining cluster medoid + FPS representatives.
2. Endpoint-connectivity screening (retaining ``one_R`` productive channels).
3. MLIP single-point energy (SPE) window screening (e.g. 50 kcal/mol above
   batch minimum SPE) + within-family farthest-point sampling (FPS) over heavy
   atoms and hydrogens participating in mapped bond changes.

Every candidate retains its full provenance, cluster assignment, family key,
and disposition without silent deletion.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def kabsch_rmsd_subset(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    atom_indices: np.ndarray | list[int] | None = None,
) -> float:
    """Proper-rotation Kabsch RMSD (Å) over fixed atom correspondence (no reflection)."""
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if atom_indices is not None:
        idx = np.asarray(atom_indices, dtype=np.int64)
        a = a[idx]
        b = b[idx]
    if len(a) == 0:
        return 0.0
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    h = ac.T @ bc
    u, s, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(u) * np.linalg.det(vt)))
    trace = float(s[0] + s[1] + d * s[2])
    msd = (float((ac ** 2).sum()) + float((bc ** 2).sum()) - 2.0 * trace) / float(len(a))
    return float(np.sqrt(max(0.0, msd)))


def pairwise_kabsch_rmsd_matrix(
    coords_list: np.ndarray | list[np.ndarray],
    atom_indices: np.ndarray | list[int] | None = None,
) -> np.ndarray:
    """Compute symmetric [M, M] fixed-mapping proper-rotation Kabsch RMSD matrix."""
    arr = np.asarray(coords_list, dtype=np.float64)
    if atom_indices is not None:
        arr = arr[:, np.asarray(atom_indices, dtype=np.int64), :]
    m, n, _ = arr.shape
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if m == 1 or n == 0:
        return np.zeros((m, m), dtype=np.float64)
    centered = arr - arr.mean(axis=1, keepdims=True)
    sq_norms = (centered ** 2).sum(axis=(1, 2))
    dist = np.zeros((m, m), dtype=np.float64)
    for i in range(m - 1):
        ci = centered[i]
        cj = centered[i + 1:]
        h = np.einsum("ni,knj->kij", ci, cj)
        u, s, vt = np.linalg.svd(h)
        d = np.sign(np.linalg.det(u) * np.linalg.det(vt))
        trace = s[:, 0] + s[:, 1] + d * s[:, 2]
        msd = (sq_norms[i] + sq_norms[i + 1:] - 2.0 * trace) / float(n)
        rmsd = np.sqrt(np.clip(msd, 0.0, None))
        dist[i, i + 1:] = rmsd
        dist[i + 1:, i] = rmsd
    return dist


def geometrical_cluster_select(
    coords_list: np.ndarray | list[np.ndarray],
    z: np.ndarray,
    *,
    rmsd_cutoff: float = 0.15,
    max_per_cluster: int = 3,
) -> dict[str, Any]:
    """ReactNexus S6.1 complete-linkage heavy-atom RMSD clustering + medoid/FPS selection."""
    arr = np.asarray(coords_list, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return {"selected_indices": [], "cluster_ids": [], "n_clusters": 0}
    z_arr = np.asarray(z, dtype=np.int64)
    heavy = np.flatnonzero(z_arr > 1)
    subset = heavy if len(heavy) >= 3 else np.arange(len(z_arr))
    if m == 1:
        return {"selected_indices": [0], "cluster_ids": [1], "n_clusters": 1}

    dmat = pairwise_kabsch_rmsd_matrix(arr, subset)
    condensed = squareform(dmat, checks=False)
    z_link = linkage(condensed, method="complete")
    cids = fcluster(z_link, t=rmsd_cutoff, criterion="distance").tolist()

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cids):
        clusters[int(cid)].append(idx)

    selected: list[int] = []
    for cid in sorted(clusters):
        members = clusters[cid]
        if len(members) <= max_per_cluster:
            selected.extend(members)
            continue
        sub_d = dmat[np.ix_(members, members)]
        # Medoid first (smallest sum of distances to cluster peers).
        medoid_local = int(np.argmin(sub_d.sum(axis=1)))
        picked_local = [medoid_local]
        while len(picked_local) < max_per_cluster:
            min_to_picked = sub_d[:, picked_local].min(axis=1)
            min_to_picked[picked_local] = -1.0
            nxt = int(np.argmax(min_to_picked))
            picked_local.append(nxt)
        selected.extend(members[i] for i in picked_local)

    selected.sort()
    return {
        "selected_indices": selected,
        "cluster_ids": [int(c) for c in cids],
        "n_clusters": len(clusters),
    }


def reactive_atom_subset(z: np.ndarray, changed_pairs: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> np.ndarray:
    """Heavy atoms plus hydrogens participating in mapped bond changes (ReactNexus S6.1)."""
    z_arr = np.asarray(z, dtype=np.int64)
    keep = set(int(i) for i in np.flatnonzero(z_arr > 1))
    for i, j in changed_pairs:
        keep.add(int(i))
        keep.add(int(j))
    if len(keep) < 3:
        return np.arange(len(z_arr), dtype=np.int64)
    return np.array(sorted(keep), dtype=np.int64)


def spe_window_and_family_fps(
    coords_list: np.ndarray | list[np.ndarray],
    z: np.ndarray,
    energies_kcal: list[float | None],
    families: list[str | None],
    changed_pairs_list: list[tuple[tuple[int, int], ...]],
    *,
    window_kcal: float = 50.0,
    max_per_family: int = 5,
    eligible_mask: list[bool] | None = None,
) -> dict[str, Any]:
    """ReactNexus S6.1 SPE window filtering + within-family FPS representative selection."""
    arr = np.asarray(coords_list, dtype=np.float64)
    m = len(arr)
    elig = [True] * m if eligible_mask is None else list(eligible_mask)
    finite_energies = [
        float(e) for e, ok in zip(energies_kcal, elig)
        if ok and e is not None and np.isfinite(e)
    ]
    if not finite_energies:
        return {
            "selected_indices": [],
            "min_spe_kcal": None,
            "dispositions": ["rejected_no_finite_spe" if ok else "ineligible" for ok in elig],
            "n_families_retained": 0,
        }
    min_spe = min(finite_energies)
    cutoff = min_spe + float(window_kcal)

    dispositions = ["ineligible"] * m
    by_family: dict[str, list[int]] = defaultdict(list)
    for idx in range(m):
        if not elig[idx]:
            dispositions[idx] = "ineligible"
            continue
        e = energies_kcal[idx]
        fam = families[idx]
        if e is None or not np.isfinite(e):
            dispositions[idx] = "rejected_nonfinite_spe"
            continue
        if fam is None:
            dispositions[idx] = "rejected_no_family"
            continue
        if float(e) > cutoff:
            dispositions[idx] = "rejected_spe_window"
            continue
        by_family[fam].append(idx)

    selected: list[int] = []
    # Sort families by their best (lowest) SPE so representative order prioritizes low barriers.
    sorted_fams = sorted(
        by_family.items(),
        key=lambda kv: min(float(energies_kcal[i]) for i in kv[1]),
    )
    for fam, members in sorted_fams:
        # Sort members by ascending SPE; lowest-SPE seeds FPS.
        members_sorted = sorted(members, key=lambda i: float(energies_kcal[i]))
        if len(members_sorted) <= max_per_family:
            for i in members_sorted:
                dispositions[i] = "selected"
                selected.append(i)
            continue
        atom_sub = reactive_atom_subset(z, changed_pairs_list[members_sorted[0]])
        dmat = pairwise_kabsch_rmsd_matrix(arr[members_sorted], atom_sub)
        picked_local = [0]
        while len(picked_local) < max_per_family:
            min_to_picked = dmat[:, picked_local].min(axis=1)
            min_to_picked[picked_local] = -1.0
            picked_local.append(int(np.argmax(min_to_picked)))
        picked_set = {members_sorted[i] for i in picked_local}
        for i in members_sorted:
            if i in picked_set:
                dispositions[i] = "selected"
                selected.append(i)
            else:
                dispositions[i] = "pruned_family_fps"

    return {
        "selected_indices": selected,
        "min_spe_kcal": float(min_spe),
        "dispositions": dispositions,
        "n_families_retained": len(sorted_fams),
    }
