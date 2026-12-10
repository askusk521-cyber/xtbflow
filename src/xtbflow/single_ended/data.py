"""Transition1x single-ended datasets with endpoint symmetrization and orientation.

Strictly enforces split isolation: endpoint symmetrization (ReactNexus S2.3)
and Simulator energy-branch orientation (ReactNexus S3.1) are applied only to
their declared training splits and never expose validation/test targets at
inference.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .graph_features import (
    ATOM_TOPO_DIM,
    ELEMENT_TO_INDEX,
    MAX_GRAPH_DIST,
    N_GRAPH_DIST_BINS,
    compute_atom_topo_features,
    compute_harmonic_factor_numpy,
    shortest_path_distances,
)

SPLITS: dict[str, int] = {"train": 0, "val": 1, "test": 2}
EV_TO_KCAL: float = 23.06054783061903


def kabsch_align_numpy(mobile: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Proper-rotation Kabsch alignment of ``mobile`` onto centered ``ref``."""
    ref_c = ref - ref.mean(axis=0, keepdims=True)
    mob_c = mobile - mobile.mean(axis=0, keepdims=True)
    h = mob_c.T @ ref_c
    u, _, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    if d == 0.0:
        d = 1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (mob_c @ rot.T).astype(np.float32)


class T1xCSRStore:
    """Read-only CSR view of ``t1x_m0_v1.npz`` with exact SHA-256 provenance."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with np.load(self.path, allow_pickle=True) as d:
            self.n_atoms = np.asarray(d["n_atoms"], dtype=np.int64)
            self.atom_off = np.asarray(d["atom_off"], dtype=np.int64)
            self.pair_off = np.asarray(d["pair_off"], dtype=np.int64)
            self.z = np.asarray(d["z"], dtype=np.int64)
            self.x_r = np.asarray(d["x_r"], dtype=np.float32)
            self.x_ts = np.asarray(d["x_ts"], dtype=np.float32)
            self.x_p = np.asarray(d["x_p"], dtype=np.float32)
            self.b_r = np.asarray(d["b_r"], dtype=np.int64)
            self.b_p = np.asarray(d["b_p"], dtype=np.int64)
            self.energies = np.asarray(d["energies"], dtype=np.float64)
            self.split = np.asarray(d["split"], dtype=np.int64)
            self.parent_id = np.asarray(d["parent_id"])
            self.rxn_key = np.asarray(d["rxn_key"])
            self.formula = np.asarray(d["formula"])
            self.smiles_r = np.asarray(d["smiles_r"])
            self.smiles_p = np.asarray(d["smiles_p"])

    def __len__(self) -> int:
        return int(len(self.n_atoms))

    def reaction(self, idx: int) -> dict:
        n = int(self.n_atoms[idx])
        a0, a1 = int(self.atom_off[idx]), int(self.atom_off[idx + 1])
        p0, p1 = int(self.pair_off[idx]), int(self.pair_off[idx + 1])
        return {
            "index": int(idx),
            "z": self.z[a0:a1],
            "x_r": self.x_r[a0:a1],
            "x_ts": self.x_ts[a0:a1],
            "x_p": self.x_p[a0:a1],
            "b_r": self.b_r[p0:p1].reshape(n, n),
            "b_p": self.b_p[p0:p1].reshape(n, n),
            "energies_ev": self.energies[idx],
            "split": int(self.split[idx]),
            "parent_id": str(self.parent_id[idx]),
            "rxn_key": str(self.rxn_key[idx]),
            "formula": str(self.formula[idx]),
            "smiles_r": str(self.smiles_r[idx]),
            "smiles_p": str(self.smiles_p[idx]),
            "charge": 0,
            "multiplicity": 1,
        }


class SingleEndedSamplerDataset(Dataset):
    """Training/evaluation dataset for single-ended TS + conserved-BE flow matching.

    When ``symmetrize_endpoints=True`` (for ``split='train'`` only), each record
    exposes both the forward reaction ``(R -> TS, P)`` and reverse reaction
    ``(P -> TS, R)`` as distinct directed training items (ReactNexus S2.3).
    """

    def __init__(
        self,
        store: T1xCSRStore,
        split: str | int,
        *,
        symmetrize_endpoints: bool = False,
        max_barrier_kcal: float | None = None,
        limit: int | None = None,
    ) -> None:
        split_id = SPLITS[split] if isinstance(split, str) else int(split)
        if symmetrize_endpoints and split_id != 0:
            raise ValueError("Endpoint symmetrization is permitted only on the training split")
        if max_barrier_kcal is not None and split_id != 0:
            raise ValueError("Barrier filtering is permitted only on the training split")

        self.store = store
        self.split_id = split_id
        self.symmetrize_endpoints = symmetrize_endpoints

        raw_indices = np.flatnonzero(store.split == split_id).tolist()
        if limit is not None:
            raw_indices = raw_indices[:limit]

        self.records: list[dict] = []
        for idx in raw_indices:
            rxn = store.reaction(int(idx))
            e_r, e_ts, e_p = rxn["energies_ev"]
            fwd_b = (e_ts - e_r) * EV_TO_KCAL
            rev_b = (e_ts - e_p) * EV_TO_KCAL

            if max_barrier_kcal is None or (0.0 < fwd_b <= max_barrier_kcal):
                self.records.append(self._pack_directed(rxn, reverse=False))
            if symmetrize_endpoints:
                if max_barrier_kcal is None or (0.0 < rev_b <= max_barrier_kcal):
                    self.records.append(self._pack_directed(rxn, reverse=True))

    @staticmethod
    def _pack_directed(rxn: dict, *, reverse: bool) -> dict:
        z = rxn["z"]
        x_ts = rxn["x_ts"] - rxn["x_ts"].mean(axis=0, keepdims=True)
        if not reverse:
            x_in_raw, b_in, b_out = rxn["x_r"], rxn["b_r"], rxn["b_p"]
            x_out_raw = rxn["x_p"]
        else:
            x_in_raw, b_in, b_out = rxn["x_p"], rxn["b_p"], rxn["b_r"]
            x_out_raw = rxn["x_r"]
        # Align endpoint geometries onto the TS frame (proper rotation, centered).
        x_in = kabsch_align_numpy(x_in_raw, x_ts)
        x_out = kabsch_align_numpy(x_out_raw, x_ts)
        adj = (b_in > 0).astype(np.int64)
        np.fill_diagonal(adj, 0)
        spd = shortest_path_distances(adj, max_dist=MAX_GRAPH_DIST)
        topo = compute_atom_topo_features(
            z, b_in, charge=int(rxn["charge"]), multiplicity=int(rxn["multiplicity"])
        )
        harm_raw = compute_harmonic_factor_numpy(b_in, r_bond=1.5, r_pair=20.0, normalize_rms=False)
        harm_norm = compute_harmonic_factor_numpy(b_in, r_bond=1.5, r_pair=20.0, normalize_rms=True)
        return {
            "index": int(rxn["index"]),
            "reverse": bool(reverse),
            "z": z,
            "x_r": x_in,
            "x_ts": x_ts.astype(np.float32),
            "x_p": x_out,
            "b_r": b_in.astype(np.float32),
            "b_p": b_out.astype(np.float32),
            "atom_topo": topo,
            "spd": spd,
            "harm_factor_raw": harm_raw,
            "harm_factor_norm": harm_norm,
            "charge": int(rxn["charge"]),
            "multiplicity": int(rxn["multiplicity"]),
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def collate_sampler_batch(items: list[dict]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    max_n = max(len(it["z"]) for it in items)
    out = {
        "z": torch.zeros((bsz, max_n), dtype=torch.long),
        "atom_mask": torch.zeros((bsz, max_n), dtype=torch.bool),
        "x_r": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "x_ts": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "x_p": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "b_r": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "b_p": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "atom_topo": torch.zeros((bsz, max_n, ATOM_TOPO_DIM), dtype=torch.float32),
        "spd": torch.full((bsz, max_n, max_n), N_GRAPH_DIST_BINS - 1, dtype=torch.long),
        "harm_factor_raw": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "harm_factor_norm": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "charge": torch.zeros(bsz, dtype=torch.float32),
        "multiplicity": torch.ones(bsz, dtype=torch.float32),
        "index": torch.tensor([it["index"] for it in items], dtype=torch.long),
    }
    for k, it in enumerate(items):
        m = len(it["z"])
        out["z"][k, :m] = torch.tensor([ELEMENT_TO_INDEX[int(v)] for v in it["z"]], dtype=torch.long)
        out["atom_mask"][k, :m] = True
        out["x_r"][k, :m] = torch.from_numpy(it["x_r"])
        out["x_ts"][k, :m] = torch.from_numpy(it["x_ts"])
        out["x_p"][k, :m] = torch.from_numpy(it["x_p"])
        out["b_r"][k, :m, :m] = torch.from_numpy(it["b_r"])
        out["b_p"][k, :m, :m] = torch.from_numpy(it["b_p"])
        out["atom_topo"][k, :m] = torch.from_numpy(it["atom_topo"])
        out["spd"][k, :m, :m] = torch.from_numpy(it["spd"])
        out["harm_factor_raw"][k, :m, :m] = torch.from_numpy(it["harm_factor_raw"])
        out["harm_factor_norm"][k, :m, :m] = torch.from_numpy(it["harm_factor_norm"])
        out["charge"][k] = float(it["charge"])
        out["multiplicity"][k] = float(it["multiplicity"])
    return out


class EndpointSimulatorDataset(Dataset):
    """Energy-oriented TS -> (X_{-1}, X_{+1}) dataset (ReactNexus S3.1).

    For every reaction, ``tau = +1`` always points to the lower-energy endpoint
    and ``tau = -1`` points to the higher-energy endpoint, expressed in the
    centered Cartesian frame of the reference TS (via proper Kabsch alignment).
    """

    def __init__(self, store: T1xCSRStore, split: str | int, *, limit: int | None = None) -> None:
        split_id = SPLITS[split] if isinstance(split, str) else int(split)
        indices = np.flatnonzero(store.split == split_id).tolist()
        if limit is not None:
            indices = indices[:limit]
        self.records: list[dict] = []
        for idx in indices:
            rxn = store.reaction(int(idx))
            e_r, _, e_p = rxn["energies_ev"]
            x_ts = (rxn["x_ts"] - rxn["x_ts"].mean(axis=0, keepdims=True)).astype(np.float32)
            x_r_al = kabsch_align_numpy(rxn["x_r"], x_ts)
            x_p_al = kabsch_align_numpy(rxn["x_p"], x_ts)
            # +1 always points to the lower-energy endpoint (ReactNexus S3.1).
            if e_p < e_r:
                x_plus, x_minus = x_p_al, x_r_al
                b_plus, b_minus = rxn["b_p"], rxn["b_r"]
                reactant_is_plus = False
            else:
                x_plus, x_minus = x_r_al, x_p_al
                b_plus, b_minus = rxn["b_r"], rxn["b_p"]
                reactant_is_plus = True
            self.records.append({
                "index": int(rxn["index"]),
                "z": rxn["z"],
                "x_ts": x_ts,
                "x_minus": x_minus,
                "x_plus": x_plus,
                "b_minus": b_minus.astype(np.float32),
                "b_plus": b_plus.astype(np.float32),
                "reactant_is_plus": bool(reactant_is_plus),
                "charge": int(rxn["charge"]),
                "multiplicity": int(rxn["multiplicity"]),
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def collate_simulator_batch(items: list[dict]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    max_n = max(len(it["z"]) for it in items)
    out = {
        "z": torch.zeros((bsz, max_n), dtype=torch.long),
        "atom_mask": torch.zeros((bsz, max_n), dtype=torch.bool),
        "x_ts": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "x_minus": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "x_plus": torch.zeros((bsz, max_n, 3), dtype=torch.float32),
        "b_minus": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "b_plus": torch.zeros((bsz, max_n, max_n), dtype=torch.float32),
        "charge": torch.zeros(bsz, dtype=torch.float32),
        "multiplicity": torch.ones(bsz, dtype=torch.float32),
        "index": torch.tensor([it["index"] for it in items], dtype=torch.long),
    }
    for k, it in enumerate(items):
        m = len(it["z"])
        out["z"][k, :m] = torch.tensor([ELEMENT_TO_INDEX[int(v)] for v in it["z"]], dtype=torch.long)
        out["atom_mask"][k, :m] = True
        out["x_ts"][k, :m] = torch.from_numpy(it["x_ts"])
        out["x_minus"][k, :m] = torch.from_numpy(it["x_minus"])
        out["x_plus"][k, :m] = torch.from_numpy(it["x_plus"])
        out["b_minus"][k, :m, :m] = torch.from_numpy(it["b_minus"])
        out["b_plus"][k, :m, :m] = torch.from_numpy(it["b_plus"])
        out["charge"][k] = float(it["charge"])
        out["multiplicity"][k] = float(it["multiplicity"])
    return out
