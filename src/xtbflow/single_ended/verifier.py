"""Stationary-point TS optimization, harmonic frequency, and IRC verifier.

Implements ReactNexus S6.2 verification on top of:
- ``AIMNet2Engine`` (reactive MLIP: ``aimnet2_rxn_0.pt`` or ``aimnet2_wb97m_d3_0.pt``)
- ``GFN2Engine`` (semi-empirical ``tblite`` GFN2-xTB)
paired with ``geomeTRIC`` TRIC transition-state optimization and bidirectional
IRC tracking. All energies are explicitly converted to Hartree and coordinates
to Bohr at the optimizer boundary, with explicit (charge, multiplicity) and a
complete cost/status accounting ledger.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any

import numpy as np

from .graph_features import ATOMIC_NUM_TO_SYMBOL, perceive_connectivity_graph
from .screening import kabsch_rmsd_subset
from .simulator import classify_endpoint_connection

BOHR_PER_ANGSTROM: float = 1.8897261246257702
ANGSTROM_PER_BOHR: float = 1.0 / BOHR_PER_ANGSTROM
HARTREE_PER_EV: float = 1.0 / 27.211386245988
HARTREE_TO_KCAL: float = 627.5094740631
EV_TO_KCAL: float = 23.06054783061903

# Standard atomic masses (amu) for harmonic vibrational analysis.
ATOMIC_MASSES: dict[int, float] = {
    1: 1.007825032,
    5: 10.81,
    6: 12.0,
    7: 14.003074005,
    8: 15.994914620,
    9: 18.998403163,
    14: 27.976926535,
    15: 30.973761998,
    16: 31.972071174,
    17: 34.968852682,
    35: 78.9183376,
}

# Conversion factor from Hartree / (Bohr^2 * amu) eigenvalues to cm^-1.
HESS_EIG_TO_CM1: float = 5140.48714376


def harmonic_frequencies_cm1(z: np.ndarray, coords_angstrom: np.ndarray, hessian_hb: np.ndarray) -> np.ndarray:
    """Compute mass-weighted vibrational frequencies (cm^-1) projecting out TR modes."""
    n = len(z)
    masses = np.array([ATOMIC_MASSES[int(a)] for a in z], dtype=np.float64)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    h = 0.5 * (hessian_hb + hessian_hb.T)
    mw = h / np.outer(sqrt_m, sqrt_m)

    # Build translational + rotational Eckart projection basis in mass-weighted coordinates.
    coords_bohr = np.asarray(coords_angstrom, dtype=np.float64) * BOHR_PER_ANGSTROM
    com = (masses[:, None] * coords_bohr).sum(axis=0) / masses.sum()
    rel = coords_bohr - com
    basis: list[np.ndarray] = []
    for axis in range(3):
        t_vec = np.zeros((n, 3), dtype=np.float64)
        t_vec[:, axis] = np.sqrt(masses)
        basis.append(t_vec.ravel())
    for axis in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[axis] = 1.0
        r_vec = np.cross(rel, e) * np.sqrt(masses)[:, None]
        if np.linalg.norm(r_vec) > 1.0e-8:
            basis.append(r_vec.ravel())
    q, _ = np.linalg.qr(np.column_stack(basis))
    # Keep only non-degenerate basis columns (5 for linear, 6 for nonlinear)
    proj = np.eye(3 * n) - q @ q.T
    mw_proj = 0.5 * (proj @ mw @ proj + (proj @ mw @ proj).T)
    eigvals = np.linalg.eigvalsh(mw_proj)
    # Remove the ~5-6 near-zero TR modes closest to 0.
    n_tr = q.shape[1]
    tr_idx = np.argsort(np.abs(eigvals))[:n_tr]
    vib_mask = np.ones(len(eigvals), dtype=bool)
    vib_mask[tr_idx] = False
    vib_eigs = eigvals[vib_mask]
    freqs = np.sign(vib_eigs) * np.sqrt(np.abs(vib_eigs)) * HESS_EIG_TO_CM1
    return np.sort(freqs)


def is_strict_first_order_saddle(freqs_cm1: np.ndarray, *, imag_cutoff_cm1: float = -50.0) -> bool:
    """ReactNexus S5.2 strict TS criterion: exactly one imaginary mode < -50 cm^-1 and no second mode < -20 cm^-1."""
    neg_strong = freqs_cm1[freqs_cm1 < imag_cutoff_cm1]
    neg_other = freqs_cm1[freqs_cm1 < -20.0]
    return len(neg_strong) == 1 and len(neg_other) == 1


class CoordinateExplosionError(RuntimeError):
    """Raised when molecular geometry dissociates/explodes beyond physical span."""


class CandidateTimeoutError(RuntimeError):
    """Raised when a single candidate exceeds its bounded wall-time budget."""


class PotentialEngine:
    """Common Hartree/Bohr energy, gradient, and Hessian interface."""

    name: str = "base"

    def __init__(
        self,
        z: np.ndarray,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        max_span_angstrom: float = 50.0,
        deadline_monotonic: float | None = None,
    ) -> None:
        self.z = np.asarray(z, dtype=np.int64)
        self.charge = int(charge)
        self.multiplicity = int(multiplicity)
        self.max_span_angstrom = float(max_span_angstrom)
        self.deadline_monotonic = deadline_monotonic
        self.calls = 0

    def _guard_coords_and_budget(self, coords_bohr: np.ndarray) -> np.ndarray:
        if self.deadline_monotonic is not None and time.monotonic() > self.deadline_monotonic:
            raise CandidateTimeoutError("candidate exceeded bounded wall-time budget")
        coords_ang = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3) * ANGSTROM_PER_BOHR
        if not np.isfinite(coords_ang).all():
            raise CoordinateExplosionError("non-finite coordinates encountered")
        span = float(np.ptp(coords_ang, axis=0).max()) if len(coords_ang) > 0 else 0.0
        if span > self.max_span_angstrom:
            raise CoordinateExplosionError(f"molecular span {span:.1f} A exceeded {self.max_span_angstrom:.1f} A")
        return coords_ang

    def energy_gradient_bohr(self, coords_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        raise NotImplementedError

    def energy_kcal_angstrom(self, coords_angstrom: np.ndarray) -> float:
        e_ha, _ = self.energy_gradient_bohr(np.asarray(coords_angstrom, dtype=np.float64) * BOHR_PER_ANGSTROM)
        return float(e_ha * HARTREE_TO_KCAL)

    def hessian_bohr(self, coords_angstrom: np.ndarray, step_bohr: float = 0.005) -> np.ndarray:
        coords = (np.asarray(coords_angstrom, dtype=np.float64) * BOHR_PER_ANGSTROM).ravel()
        dim = len(coords)
        h = np.empty((dim, dim), dtype=np.float64)
        for j in range(dim):
            dx = np.zeros(dim, dtype=np.float64)
            dx[j] = step_bohr
            _, gp = self.energy_gradient_bohr(coords + dx)
            _, gm = self.energy_gradient_bohr(coords - dx)
            h[:, j] = (gp - gm) / (2.0 * step_bohr)
        return 0.5 * (h + h.T)


class AIMNet2Engine(PotentialEngine):
    """AIMNet2 reactive / DFT-level MLIP wrapped in Hartree/Bohr units."""

    def __init__(
        self,
        z: np.ndarray,
        calculator: Any,
        *,
        model_name: str = "aimnet2",
        charge: int = 0,
        multiplicity: int = 1,
    ) -> None:
        super().__init__(z, charge=charge, multiplicity=multiplicity)
        self.calc = calculator
        self.name = model_name

    def energy_gradient_bohr(self, coords_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        coords_ang = self._guard_coords_and_budget(coords_bohr)
        res = self.calc(
            {"coord": coords_ang, "numbers": self.z, "charge": float(self.charge), "mult": float(self.multiplicity)},
            forces=True,
        )
        self.calls += 1
        e_raw = res["energy"]
        e_ev = float(e_raw.detach().item()) if hasattr(e_raw, "detach") else float(e_raw)
        f_raw = res["forces"]
        forces_ev_ang = (
            f_raw.detach().cpu().numpy().astype(np.float64).reshape(-1, 3)
            if hasattr(f_raw, "detach")
            else np.asarray(f_raw, dtype=np.float64).reshape(-1, 3)
        )
        # grad_ha_bohr = -forces_ev_ang * HARTREE_PER_EV * ANGSTROM_PER_BOHR
        e_ha = e_ev * HARTREE_PER_EV
        grad_ha_bohr = (-forces_ev_ang * HARTREE_PER_EV * ANGSTROM_PER_BOHR).ravel()
        return e_ha, grad_ha_bohr


class GFN2Engine(PotentialEngine):
    """Semi-empirical tblite GFN2-xTB engine in Hartree/Bohr units."""

    name = "GFN2-xTB"

    def energy_gradient_bohr(self, coords_bohr: np.ndarray) -> tuple[float, np.ndarray]:
        from tblite.interface import Calculator

        self._guard_coords_and_budget(coords_bohr)
        coords = np.asarray(coords_bohr, dtype=np.float64).reshape(-1, 3)
        uhf = int(self.multiplicity - 1)
        calc = Calculator("GFN2-xTB", self.z.astype(np.int32), coords, charge=self.charge, uhf=uhf)
        calc.set("verbosity", 0)
        calc.set("accuracy", 0.1)
        calc.set("max-iter", 250)
        res = calc.singlepoint()
        self.calls += 1
        return float(res.get("energy")), np.asarray(res.get("gradient"), dtype=np.float64).ravel()


def _run_geometric(
    engine: PotentialEngine,
    coords_angstrom: np.ndarray,
    work_dir: Path,
    **params: Any,
) -> list[np.ndarray]:
    from geometric.engine import Engine
    from geometric.errors import GeomOptNotConvergedError
    from geometric.molecule import Molecule
    from geometric.optimize import run_optimizer

    class _Adapter(Engine):
        def __init__(self) -> None:
            mol = Molecule()
            mol.elem = [ATOMIC_NUM_TO_SYMBOL[int(v)] for v in engine.z]
            mol.xyzs = [np.asarray(coords_angstrom, dtype=np.float64)]
            mol.comms = [""]
            mol.build_topology()
            super().__init__(mol)

        def calc_new(self, coords: np.ndarray, dirname: str) -> dict[str, Any]:
            e, g = engine.energy_gradient_bohr(coords)
            return {"energy": e, "gradient": g}

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    prev_cwd = os.getcwd()
    log_file = work_dir / "geometric.log"
    try:
        os.chdir(work_dir)
        with log_file.open("w", encoding="utf-8") as lf, contextlib.redirect_stdout(lf), contextlib.redirect_stderr(lf):
            prog = run_optimizer(
                customengine=_Adapter(),
                input="geometric.in",
                prefix="opt",
                coordsys="tric",
                qdata=False,
                **params,
            )
        return [np.asarray(frame, dtype=np.float64) for frame in prog.xyzs]
    except GeomOptNotConvergedError:
        return []
    finally:
        os.chdir(prev_cwd)


def optimize_minimum(
    engine: PotentialEngine,
    coords_angstrom: np.ndarray,
    work_dir: Path,
    *,
    maxiter: int = 120,
) -> tuple[np.ndarray | None, float | None]:
    """Optimize a minimum structure and return ``(x_opt_angstrom, energy_hartree)``."""
    try:
        frames = _run_geometric(engine, coords_angstrom, work_dir, maxiter=maxiter)
        if not frames:
            return None, None
        x_opt = frames[-1]
        e_ha, _ = engine.energy_gradient_bohr(x_opt * BOHR_PER_ANGSTROM)
        return x_opt, float(e_ha)
    except Exception:
        return None, None


def verify_ts_candidate(
    engine: PotentialEngine,
    x_ts_init: np.ndarray,
    adj_r: np.ndarray,
    work_dir: Path,
    *,
    e_reactant_hartree: float | None = None,
    imag_cutoff_cm1: float = -50.0,
    ts_maxiter: int = 120,
    irc_maxiter: int = 150,
    end_maxiter: int = 60,
    candidate_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Full ReactNexus S6.2 TS opt -> Hessian freq -> bidirectional IRC -> endpoint match."""
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    prev_deadline = engine.deadline_monotonic
    engine.deadline_monotonic = t0 + float(candidate_timeout_s) if candidate_timeout_s > 0 else None
    calls_before = engine.calls
    use_alarm = (
        candidate_timeout_s > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    prev_alarm_handler = None
    if use_alarm:
        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise CandidateTimeoutError(f"candidate exceeded {candidate_timeout_s:.0f}s SIGALRM timeout")
        prev_alarm_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(max(1, int(round(candidate_timeout_s))))
    z = engine.z
    heavy_idx = np.flatnonzero(z > 1)
    x_init = np.asarray(x_ts_init, dtype=np.float64)

    out: dict[str, Any] = {
        "engine": engine.name,
        "charge": engine.charge,
        "multiplicity": engine.multiplicity,
        "status": "NOT_RUN",
        "strict_ts": False,
        "irc_converged": False,
        "irc_r_match": False,
        "irc_label": None,
        "imag_freq_cm1": None,
        "n_imag_below_cutoff": 0,
        "ts_energy_hartree": None,
        "barrier_kcal": None,
        "refinement_rmsd_heavy": None,
        "refinement_rmsd_all": None,
        "x_ts_opt": None,
        "x_end_minus": None,
        "x_end_plus": None,
        "adj_end_minus": None,
        "adj_end_plus": None,
        "adj_product": None,
        "changed_pairs": [],
        "error": None,
    }

    def _finish(status: str) -> dict[str, Any]:
        if use_alarm:
            signal.alarm(0)
            if prev_alarm_handler is not None:
                signal.signal(signal.SIGALRM, prev_alarm_handler)
        engine.deadline_monotonic = prev_deadline
        out["status"] = status
        out["gradient_calls"] = int(engine.calls - calls_before)
        out["wall_seconds"] = float(time.monotonic() - t0)
        return out

    try:
        h_init = engine.hessian_bohr(x_init)
        init_hess_path = work_dir / "init.hess"
        np.savetxt(init_hess_path, h_init)

        ts_frames = _run_geometric(
            engine,
            x_init,
            work_dir / "ts",
            transition=True,
            hessian="file:" + str(init_hess_path),
            maxiter=ts_maxiter,
        )
        if not ts_frames:
            return _finish("TS_OPT_FAILED")

        x_ts = ts_frames[-1]
        h_final = engine.hessian_bohr(x_ts)
        freqs = harmonic_frequencies_cm1(z, x_ts, h_final)
        e_ts, _ = engine.energy_gradient_bohr(x_ts * BOHR_PER_ANGSTROM)

        out["ts_energy_hartree"] = float(e_ts)
        out["x_ts_opt"] = x_ts.tolist()
        out["imag_freq_cm1"] = float(freqs[0]) if len(freqs) else None
        out["n_imag_below_cutoff"] = int(np.sum(freqs < imag_cutoff_cm1))
        out["refinement_rmsd_all"] = kabsch_rmsd_subset(x_init, x_ts)
        out["refinement_rmsd_heavy"] = kabsch_rmsd_subset(x_init, x_ts, heavy_idx if len(heavy_idx) >= 3 else None)
        if e_reactant_hartree is not None:
            out["barrier_kcal"] = float((e_ts - e_reactant_hartree) * HARTREE_TO_KCAL)

        if not is_strict_first_order_saddle(freqs, imag_cutoff_cm1=imag_cutoff_cm1):
            return _finish("NOT_FIRST_ORDER_SADDLE")
        out["strict_ts"] = True

        final_hess_path = work_dir / "final.hess"
        np.savetxt(final_hess_path, h_final)
        irc_frames = _run_geometric(
            engine,
            x_ts,
            work_dir / "irc",
            irc=True,
            irc_direction="both",
            hessian="file:" + str(final_hess_path),
            trust=0.2,
            tmax=0.2,
            maxiter=irc_maxiter,
        )
        if len(irc_frames) < 2:
            return _finish("IRC_FAILED")
        out["irc_converged"] = True

        # Optimize both IRC terminal frames into local minima (falling back to raw IRC ends if needed).
        end_coords = []
        end_adjs = []
        for idx_end, raw_end in enumerate((irc_frames[0], irc_frames[-1])):
            x_opt, _ = optimize_minimum(engine, raw_end, work_dir / f"end_{idx_end}", maxiter=end_maxiter)
            use_x = x_opt if x_opt is not None else raw_end
            end_coords.append(use_x)
            end_adjs.append(perceive_connectivity_graph(z, use_x))

        out["x_end_minus"] = end_coords[0].tolist()
        out["x_end_plus"] = end_coords[1].tolist()
        out["adj_end_minus"] = end_adjs[0].tolist()
        out["adj_end_plus"] = end_adjs[1].tolist()

        conn = classify_endpoint_connection(adj_r, end_adjs[0], end_adjs[1])
        out["irc_label"] = conn["label"]
        out["irc_r_match"] = conn["label"] in {"one_R", "both_R"}
        out["changed_pairs"] = [list(p) for p in conn["changed_pairs"]]
        if conn["adj_product"] is not None:
            out["adj_product"] = conn["adj_product"].tolist()

        if conn["label"] == "one_R" and conn["productive"]:
            return _finish("PRODUCTIVE_TS_PASS")
        if conn["label"] == "both_R":
            return _finish("RETURN_TO_REACTANT_BOTH_R")
        return _finish("OFF_REACTANT_NO_R")
    except CoordinateExplosionError as exc:
        out["error"] = str(exc)
        return _finish("COORDINATE_EXPLOSION")
    except CandidateTimeoutError as exc:
        out["error"] = str(exc)
        return _finish("CANDIDATE_TIMEOUT")
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return _finish("ENGINE_ERROR")
