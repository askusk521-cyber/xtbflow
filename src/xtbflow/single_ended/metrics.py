"""Evaluation metrics matching M0/V1 catalog benchmarks and ReactNexus S5.1–S5.2.

Provides:
- Exact automorphism-aware event recall, Kabsch TS RMSD, hit@delta curves,
  validity rate, event-geometry consistency, and parent-grouped paired bootstrap
  95% CIs (bit-for-bit compatible with ``e84e330:src/xtbflow/m0/metrics.py``).
- ReactNexus S5.1 physical TS/IRC verification summaries (valid-TS %, R-match %,
  productive-connection %, refinement RMSD heavy/all-atom medians & P90, Wilson CIs).
- ReactNexus S5.2 Simulator raw and screened endpoint-agreement metrics.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np

from .graph_features import VALENCE_ELECTRONS

DELTAS: tuple[float, ...] = tuple(round(0.1 * k, 1) for k in range(1, 11))


def change_set(b_r: np.ndarray, b_p: np.ndarray) -> frozenset[tuple[int, int]]:
    changed = np.triu((b_r > 0) != (b_p > 0), k=1)
    return frozenset((int(i), int(j)) for i, j in np.argwhere(changed))


def canonical_change_family(
    b_r: np.ndarray,
    adj_p: np.ndarray,
    perms: np.ndarray | None = None,
) -> str:
    """Canonical string key for a mapped bond-change pattern up to reactant automorphisms."""
    pairs = change_set(b_r, adj_p)
    if perms is None or len(perms) == 0:
        canon = tuple(sorted(pairs))
    else:
        best: tuple[tuple[int, int], ...] | None = None
        for pi in perms:
            rel = tuple(sorted(tuple(sorted((int(pi[i]), int(pi[j])))) for i, j in pairs))
            if best is None or rel < best:
                best = rel
        canon = best if best is not None else ()
    return "|".join(f"{i}-{j}" for i, j in canon) if canon else "NO_CHANGE"


def be_to_mol(z: np.ndarray, b: np.ndarray, sanitize: bool = True):
    from rdkit import Chem

    order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    mol = Chem.RWMol()
    n = len(z)
    for i in range(n):
        atom = Chem.Atom(int(z[i]))
        atom.SetFormalCharge(int(VALENCE_ELECTRONS[int(z[i])] - int(np.asarray(b)[i].sum())))
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i in range(n):
        for j in range(i + 1, n):
            bo = int(b[i, j])
            if bo > 0:
                mol.AddBond(i, j, order[bo])
    mol = mol.GetMol()
    if sanitize:
        Chem.SanitizeMol(mol)
    else:
        mol.UpdatePropertyCache(strict=False)
    return mol


def is_valid_product(z: np.ndarray, b_r: np.ndarray, b_dec: np.ndarray | None) -> bool:
    if b_dec is None or len(change_set(b_r, b_dec)) == 0:
        return False
    try:
        be_to_mol(z, b_dec, sanitize=True)
    except Exception:
        return False
    return True


def automorphisms(z: np.ndarray, b_r: np.ndarray, max_matches: int = 10000) -> tuple[np.ndarray, bool]:
    """Return all reactant graph automorphisms ``perms[k][q] = pi(q)``."""
    try:
        mol = be_to_mol(z, b_r, sanitize=True)
        matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False, maxMatches=max_matches)
    except Exception:
        matches = ()
    if not matches:
        return np.arange(len(z))[None, :], False
    return np.asarray(matches, dtype=np.int64), len(matches) >= max_matches


def reference_index(ref_pairs: frozenset[tuple[int, int]], perms: np.ndarray) -> dict:
    index: dict = defaultdict(list)
    for k, pi in enumerate(perms):
        relabelled = frozenset(tuple(sorted((int(pi[i]), int(pi[j])))) for i, j in ref_pairs)
        index[relabelled].append(k)
    return index


def batched_kabsch_rmsd(mobile: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``mobile [K, N, 3]``, ``ref [N, 3]`` -> ``[K]`` proper-rotation RMSD (Å)."""
    m = mobile - mobile.mean(axis=1, keepdims=True)
    r = ref - ref.mean(axis=0)
    h = np.einsum("kni,nj->kij", m, r)
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    trace = s[:, 0] + s[:, 1] + d * s[:, 2]
    msd = ((m ** 2).sum(axis=(1, 2)) + (r ** 2).sum() - 2.0 * trace) / ref.shape[0]
    return np.sqrt(np.clip(msd, 0.0, None))


def evaluate_query_catalog(
    z: np.ndarray,
    b_r: np.ndarray,
    x_r: np.ndarray,
    b_p_ref: np.ndarray,
    x_ts_ref: np.ndarray,
    cand_b_dec: list[np.ndarray | None],
    cand_x: np.ndarray,
    perms: np.ndarray,
) -> dict[str, Any]:
    """Exact M0 catalog evaluation for one query reaction and its S candidates."""
    index = reference_index(change_set(b_r, b_p_ref), perms)
    d_r = np.linalg.norm(x_r[:, None] - x_r[None], axis=-1)
    valid: list[bool] = []
    best_rmsd: list[float] = []
    consistency: list[float] = []
    events: set[frozenset[tuple[int, int]]] = set()
    # Also measure geometry-only best TS RMSD over all candidates (useful for graph-only & recall analysis).
    geom_only_best = float(
        min(float(batched_kabsch_rmsd(x[perms], x_ts_ref).min()) for x in cand_x)
    ) if len(cand_x) > 0 else float("inf")

    for b_dec, x in zip(cand_b_dec, cand_x):
        ok = is_valid_product(z, b_r, b_dec)
        valid.append(ok)
        if not ok or b_dec is None:
            continue
        pairs = change_set(b_r, b_dec)
        events.add(pairs)
        d_c = np.linalg.norm(x[:, None] - x[None], axis=-1)
        agree = [(d_c[i, j] < d_r[i, j]) if b_dec[i, j] > 0 else (d_c[i, j] > d_r[i, j]) for i, j in pairs]
        consistency.append(float(np.mean(agree)))
        ks = index.get(pairs)
        if ks:
            best_rmsd.append(float(batched_kabsch_rmsd(x[perms[ks]], x_ts_ref).min()))

    best = min(best_rmsd) if best_rmsd else float("inf")
    return {
        "valid_frac": float(np.mean(valid)) if valid else 0.0,
        "hit_event": bool(best_rmsd),
        "hit": {str(d): bool(best <= d) for d in DELTAS},
        "best_rmsd": float(best) if best_rmsd else None,
        "geom_only_best_rmsd": float(geom_only_best) if np.isfinite(geom_only_best) else None,
        "geom_only_hit": {str(d): bool(geom_only_best <= d) for d in DELTAS},
        "consistency": float(np.mean(consistency)) if consistency else None,
        "unique_valid_events": len(events),
    }


def parent_means(per_query: dict[int, float], parent_of: dict[int, str]) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for q, val in per_query.items():
        groups[parent_of[q]].append(float(val))
    return {p: float(np.mean(v)) for p, v in groups.items()}


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_boot: int = 10000, seed: int = 20261007) -> dict[str, Any]:
    if set(a) != set(b):
        raise ValueError("Arms must cover the exact same parent set")
    parents = sorted(a)
    va = np.array([a[p] for p in parents], dtype=np.float64)
    vb = np.array([b[p] for p in parents], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(parents), size=(n_boot, len(parents)))
    diffs = (vb[idx] - va[idx]).mean(axis=1)
    return {
        "M_A": float(va.mean()),
        "M_B": float(vb.mean()),
        "delta": float((vb - va).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "n_parents": len(parents),
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize_physical_verification(records: list[dict[str, Any]]) -> dict[str, Any]:
    """ReactNexus S5.1 fixed-denominator verification metrics."""
    n = len(records)
    valid_ts = [r for r in records if r.get("strict_ts")]
    r_match = [r for r in records if r.get("strict_ts") and r.get("irc_r_match")]
    productive = [r for r in records if r.get("status") == "PRODUCTIVE_TS_PASS"]
    heavy_rmsds = [float(r["refinement_rmsd_heavy"]) for r in valid_ts if r.get("refinement_rmsd_heavy") is not None]
    all_rmsds = [float(r["refinement_rmsd_all"]) for r in valid_ts if r.get("refinement_rmsd_all") is not None]
    status_counts: dict[str, int] = defaultdict(int)
    for r in records:
        status_counts[str(r.get("status", "UNKNOWN"))] += 1
    return {
        "n_candidates": n,
        "valid_ts_count": len(valid_ts),
        "valid_ts_rate": len(valid_ts) / n if n else 0.0,
        "valid_ts_ci95": wilson_ci(len(valid_ts), n),
        "r_match_count": len(r_match),
        "r_match_rate": len(r_match) / n if n else 0.0,
        "r_match_ci95": wilson_ci(len(r_match), n),
        "productive_count": len(productive),
        "productive_rate": len(productive) / n if n else 0.0,
        "productive_ci95": wilson_ci(len(productive), n),
        "refinement_rmsd_heavy_median": float(np.median(heavy_rmsds)) if heavy_rmsds else None,
        "refinement_rmsd_heavy_mean": float(np.mean(heavy_rmsds)) if heavy_rmsds else None,
        "refinement_rmsd_heavy_p90": float(np.percentile(heavy_rmsds, 90)) if heavy_rmsds else None,
        "refinement_rmsd_all_median": float(np.median(all_rmsds)) if all_rmsds else None,
        "refinement_rmsd_all_mean": float(np.mean(all_rmsds)) if all_rmsds else None,
        "refinement_rmsd_all_p90": float(np.percentile(all_rmsds, 90)) if all_rmsds else None,
        "status_counts": dict(sorted(status_counts.items())),
        "total_gradient_calls": int(sum(int(r.get("gradient_calls", 0)) for r in records)),
        "total_wall_seconds": float(sum(float(r.get("wall_seconds", 0.0)) for r in records)),
    }
