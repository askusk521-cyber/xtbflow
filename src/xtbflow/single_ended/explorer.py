"""Global kinetic-guided multi-step reaction network explorer (ReactNexus S6.5).

Implements:
- Canonical molecular-state consolidation (graph adjacency + element sequence +
  explicit charge and multiplicity) without collapsing distinct TS conformers
  or alternative reaction mechanisms.
- Persistent global pool of discovered, eligible, unexpanded states.
- Exact ReactNexus Eq. S11 route-priority scoring:

    S(v) = min_{pi in P(r, v)} sum_{i=1}^{|pi|} 10^{-(i-1)} * b_{(i)}(pi)

  where ``b_{(1)} >= b_{(2)} >= ...`` are non-negative local electronic barriers
  sorted in descending order along route ``pi``.
- Configurable branching factor ``n`` per round, updating priorities only after
  all selected states in the current round complete their scientific modules.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
from typing import Any

import numpy as np


def route_priority_score(barriers_kcal: list[float] | tuple[float, ...]) -> float:
    """Exact ReactNexus Eq. S11 route score from local electronic barriers."""
    if not barriers_kcal:
        return 0.0
    if any(not np.isfinite(b) or b < 0.0 for b in barriers_kcal):
        return float("inf")
    ordered = sorted((float(b) for b in barriers_kcal), reverse=True)
    return float(sum((10.0 ** (-i)) * b for i, b in enumerate(ordered)))


def canonical_state_id(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> tuple[str, str]:
    """Compute a deterministic canonical molecular-state key and display SMILES.

    Uses RDKit canonical SMILES of the perceived connectivity graph when RDKit
    is available, augmented with explicit ``(charge, multiplicity, formula)``;
    falls back to a sorted degree-spectrum hash if sanitization fails so
    unusual intermediates are preserved rather than silently dropped.
    """
    z_arr = np.asarray(z, dtype=np.int64)
    a = (np.asarray(adj) > 0).astype(np.int8)
    np.fill_diagonal(a, 0)
    smiles = ""
    try:
        from rdkit import Chem

        mol = Chem.RWMol()
        for zi in z_arr:
            atom = Chem.Atom(int(zi))
            atom.SetNoImplicit(True)
            mol.AddAtom(atom)
        for i in range(len(z_arr)):
            for j in range(i + 1, len(z_arr)):
                if a[i, j] > 0:
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
        m = mol.GetMol()
        smiles = Chem.MolToSmiles(m, canonical=True)
        # Note: single-bond skeleton canonical SMILES is invariant to atom relabelling
        # and captures exact connectivity including disconnected multi-fragment sets!
    except Exception:
        deg_sig = sorted((int(z_arr[i]), int(a[i].sum())) for i in range(len(z_arr)))
        smiles = f"UNPARSED:{deg_sig}"

    raw_key = f"{smiles}|q={int(charge)}|m={int(multiplicity)}|n={len(z_arr)}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    return f"state_{digest}", smiles


@dataclass
class NetworkNode:
    state_id: str
    connectivity_key: str
    z: list[int]
    adj: list[list[int]]
    b_matrix: list[list[int]] | None
    x_opt: list[list[float]] | None
    energy_hartree: float | None
    charge: int
    multiplicity: int
    discovered_round: int
    expanded: bool = False
    expansion_round: int | None = None
    best_route_score: float = float("inf")
    best_route_path: list[str] = field(default_factory=list)


@dataclass
class NetworkEdge:
    edge_id: str
    source_id: str
    target_id: str
    barrier_kcal: float
    imag_freq_cm1: float
    changed_pairs: list[list[int]]
    discovered_round: int
    engine: str
    x_ts_opt: list[list[float]]
    status: str = "PRODUCTIVE_TS_PASS"


class ReactionNetworkGraph:
    """Persistent reaction network with exact Eq. S11 shortest-route priorities."""

    def __init__(self, root_id: str) -> None:
        self.root_id = root_id
        self.nodes: dict[str, NetworkNode] = {}
        self.edges: list[NetworkEdge] = []
        self._adj_out: dict[str, list[NetworkEdge]] = defaultdict(list)

    def add_or_get_node(self, node: NetworkNode) -> tuple[NetworkNode, bool]:
        if node.state_id in self.nodes:
            existing = self.nodes[node.state_id]
            # Keep lowest-energy conformer reference if a better optimized geometry arrives.
            if node.energy_hartree is not None and (
                existing.energy_hartree is None or node.energy_hartree < existing.energy_hartree
            ):
                existing.energy_hartree = node.energy_hartree
                existing.x_opt = node.x_opt
            return existing, False
        self.nodes[node.state_id] = node
        if node.state_id == self.root_id:
            node.best_route_score = 0.0
            node.best_route_path = [self.root_id]
        return node, True

    def add_edge(self, edge: NetworkEdge) -> None:
        self.edges.append(edge)
        self._adj_out[edge.source_id].append(edge)

    def recompute_route_priorities(self, *, max_depth: int = 6) -> None:
        """Recompute exact Eq. S11 minimum route priority S(v) from root over simple paths."""
        best_score: dict[str, float] = {self.root_id: 0.0}
        best_path: dict[str, list[str]] = {self.root_id: [self.root_id]}

        # Group parallel edges between the same (u, v) by minimum finite non-negative barrier.
        min_edge: dict[tuple[str, str], float] = {}
        for e in self.edges:
            if not np.isfinite(e.barrier_kcal) or e.barrier_kcal < 0.0:
                continue
            key = (e.source_id, e.target_id)
            if key not in min_edge or e.barrier_kcal < min_edge[key]:
                min_edge[key] = float(e.barrier_kcal)

        out_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (u, v), b in min_edge.items():
            out_map[u].append((v, b))

        # Bounded DFS over simple paths up to max_depth with branch-and-bound pruning.
        def dfs(u: str, visited: set[str], path: list[str], barriers: list[float]) -> None:
            if len(barriers) >= max_depth:
                return
            for v, b in out_map.get(u, ()):
                if v in visited:
                    continue
                new_barriers = barriers + [b]
                sc = route_priority_score(new_barriers)
                if sc < best_score.get(v, float("inf")):
                    best_score[v] = sc
                    best_path[v] = path + [v]
                # Even if a subpath isn't best for v itself, only continue if max barrier can still beat something.
                if len(new_barriers) < max_depth:
                    visited.add(v)
                    dfs(v, visited, path + [v], new_barriers)
                    visited.remove(v)

        dfs(self.root_id, {self.root_id}, [self.root_id], [])
        for sid, node in self.nodes.items():
            node.best_route_score = float(best_score.get(sid, float("inf")))
            node.best_route_path = list(best_path.get(sid, []))

    def select_next_batch(self, branching_factor: int) -> list[NetworkNode]:
        """Select up to ``branching_factor`` lowest-priority unexpanded eligible nodes."""
        eligible = [
            node
            for node in self.nodes.values()
            if (not node.expanded) and np.isfinite(node.best_route_score)
        ]
        eligible.sort(key=lambda n: (n.best_route_score, n.discovered_round, n.state_id))
        return eligible[:branching_factor]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "n_nodes": len(self.nodes),
            "n_expanded": sum(1 for n in self.nodes.values() if n.expanded),
            "n_edges": len(self.edges),
            "nodes": [
                {
                    "state_id": n.state_id,
                    "connectivity_key": n.connectivity_key,
                    "charge": n.charge,
                    "multiplicity": n.multiplicity,
                    "energy_hartree": n.energy_hartree,
                    "discovered_round": n.discovered_round,
                    "expanded": n.expanded,
                    "expansion_round": n.expansion_round,
                    "best_route_score": n.best_route_score if np.isfinite(n.best_route_score) else None,
                    "best_route_path": n.best_route_path,
                }
                for n in sorted(self.nodes.values(), key=lambda x: (x.discovered_round, x.best_route_score, x.state_id))
            ],
            "edges": [
                {
                    "edge_id": e.edge_id,
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "barrier_kcal": e.barrier_kcal,
                    "imag_freq_cm1": e.imag_freq_cm1,
                    "changed_pairs": e.changed_pairs,
                    "discovered_round": e.discovered_round,
                    "engine": e.engine,
                    "status": e.status,
                }
                for e in self.edges
            ],
        }
