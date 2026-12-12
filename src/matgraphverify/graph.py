"""Crystal, composition, and molecular graph builders for MatGraphVerify."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from pymatgen.core import Composition, Element, Structure
from rdkit import Chem

ELEMENT_FEAT_DIM = 11
EDGE_FEAT_DIM = 16


def element_features(el: Element) -> list[float]:
    """Compute a normalized physical feature vector for a ``pymatgen.core.Element``."""
    electronegativity = float(el.X) if (el.X is not None and not math.isnan(el.X)) else 1.8
    radius = float(el.atomic_radius) if el.atomic_radius else 1.5
    mass = float(el.atomic_mass) if el.atomic_mass else float(el.Z) * 2.0
    mendeleev = float(el.mendeleev_no) if el.mendeleev_no is not None else 50.0
    max_ox = float(el.max_oxidation_state) if el.max_oxidation_state is not None else 0.0
    return [
        float(el.Z) / 100.0,
        float(el.group or 0) / 18.0,
        float(el.row or 0) / 7.0,
        electronegativity / 4.0,
        radius / 3.0,
        mass / 250.0,
        mendeleev / 105.0,
        1.0 if el.is_metal else 0.0,
        1.0 if el.is_metalloid else 0.0,
        1.0 if (el.is_halogen or el.is_chalcogen) else 0.0,
        max_ox / 8.0,
    ]


def _gaussian_rbf(distances: np.ndarray, dmin: float = 0.0, dmax: float = 6.0) -> np.ndarray:
    centers = np.linspace(dmin, dmax, EDGE_FEAT_DIM, dtype=np.float32)
    step = (dmax - dmin) / max(EDGE_FEAT_DIM - 1, 1)
    gamma = 1.0 / (step**2)
    diff = distances[:, None].astype(np.float32) - centers[None, :]
    return np.exp(-gamma * (diff**2)).astype(np.float32)


@dataclass
class GraphData:
    """Single crystal, composition, or molecular graph tensor bundle."""

    node_feats: torch.Tensor  # [N, ELEMENT_FEAT_DIM]
    node_weights: torch.Tensor  # [N]
    edge_index: torch.Tensor  # [2, E] (src, dst)
    edge_attr: torch.Tensor  # [E, EDGE_FEAT_DIM]
    is_crystal: bool


@dataclass
class BatchedGraph:
    """Collated mini-batch of ``GraphData`` graphs."""

    node_feats: torch.Tensor
    node_weights: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch_index: torch.Tensor
    num_graphs: int


def structure_to_graph(
    structure: Structure,
    cutoff: float = 6.0,
    max_neighbors: int = 12,
) -> GraphData:
    """Convert a periodic ``pymatgen.Structure`` to a radius-cutoff crystal graph."""
    n_sites = len(structure)
    node_feats = torch.tensor(
        [element_features(site.specie) for site in structure],
        dtype=torch.float32,
    )
    node_weights = torch.full((n_sites,), 1.0 / max(n_sites, 1), dtype=torch.float32)

    center_idx, neighbor_idx, _offset, distances = structure.get_neighbor_list(r=cutoff)
    if len(center_idx) == 0:
        src = np.arange(n_sites, dtype=np.int64)
        dst = np.arange(n_sites, dtype=np.int64)
        dists = np.zeros(n_sites, dtype=np.float32)
    else:
        # Keep up to nearest max_neighbors per site for deterministic memory & invariance.
        keep_src: list[int] = []
        keep_dst: list[int] = []
        keep_dist: list[float] = []
        order = np.argsort(distances, kind="stable")
        counts = np.zeros(n_sites, dtype=np.int64)
        for idx in order:
            c = int(center_idx[idx])
            if counts[c] < max_neighbors:
                keep_src.append(int(neighbor_idx[idx]))
                keep_dst.append(c)
                keep_dist.append(float(distances[idx]))
                counts[c] += 1
        # Add self-loops for any isolated sites so every node participates in message passing.
        for site_idx in range(n_sites):
            if counts[site_idx] == 0:
                keep_src.append(site_idx)
                keep_dst.append(site_idx)
                keep_dist.append(0.0)
        src = np.asarray(keep_src, dtype=np.int64)
        dst = np.asarray(keep_dst, dtype=np.int64)
        dists = np.asarray(keep_dist, dtype=np.float32)

    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_attr = torch.from_numpy(_gaussian_rbf(dists, dmin=0.0, dmax=cutoff))
    return GraphData(
        node_feats=node_feats,
        node_weights=node_weights,
        edge_index=edge_index,
        edge_attr=edge_attr,
        is_crystal=True,
    )


def composition_to_graph(composition: Composition) -> GraphData:
    """Convert a ``pymatgen.Composition`` into a weighted stoichiometric element graph."""
    reduced = composition.reduced_composition
    elements = sorted(reduced.elements, key=lambda el: el.Z)
    n_el = len(elements)
    node_feats = torch.tensor([element_features(el) for el in elements], dtype=torch.float32)
    fractions = np.array([reduced.get_atomic_fraction(el) for el in elements], dtype=np.float32)
    node_weights = torch.from_numpy(fractions)

    src_list: list[int] = []
    dst_list: list[int] = []
    pseudo_dists: list[float] = []
    for i in range(n_el):
        for j in range(n_el):
            src_list.append(i)
            dst_list.append(j)
            r_i = float(elements[i].atomic_radius or 1.5)
            r_j = float(elements[j].atomic_radius or 1.5)
            x_i = float(elements[i].X if not math.isnan(elements[i].X) else 1.8)
            x_j = float(elements[j].X if not math.isnan(elements[j].X) else 1.8)
            # Proxy interatomic separation + electronegativity mismatch mapped into [0, 6].
            pseudo_dists.append(min(6.0, r_i + r_j + 0.5 * abs(x_i - x_j)) if i != j else 0.0)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.from_numpy(_gaussian_rbf(np.asarray(pseudo_dists, dtype=np.float32)))
    return GraphData(
        node_feats=node_feats,
        node_weights=node_weights,
        edge_index=edge_index,
        edge_attr=edge_attr,
        is_crystal=False,
    )


def smiles_to_graph(smiles: str) -> GraphData:
    """Convert a molecular SMILES string into an RDKit atom-bond graph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    n_atoms = mol.GetNumAtoms()
    feats = [element_features(Element.from_Z(atom.GetAtomicNum())) for atom in mol.GetAtoms()]
    node_feats = torch.tensor(feats, dtype=torch.float32)
    node_weights = torch.full((n_atoms,), 1.0 / max(n_atoms, 1), dtype=torch.float32)

    src_list: list[int] = []
    dst_list: list[int] = []
    bond_dists: list[float] = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        # Shorter effective bond length for higher bond order.
        order = max(1.0, float(bond.GetBondTypeAsDouble()))
        eff_dist = 2.2 / math.sqrt(order)
        src_list.extend([u, v])
        dst_list.extend([v, u])
        bond_dists.extend([eff_dist, eff_dist])
    for idx in range(n_atoms):
        src_list.append(idx)
        dst_list.append(idx)
        bond_dists.append(0.0)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.from_numpy(_gaussian_rbf(np.asarray(bond_dists, dtype=np.float32)))
    return GraphData(
        node_feats=node_feats,
        node_weights=node_weights,
        edge_index=edge_index,
        edge_attr=edge_attr,
        is_crystal=False,
    )


def collate_graphs(graphs: list[GraphData]) -> BatchedGraph:
    """Collate a list of ``GraphData`` objects into a single ``BatchedGraph``."""
    node_feats_list: list[torch.Tensor] = []
    node_weights_list: list[torch.Tensor] = []
    edge_index_list: list[torch.Tensor] = []
    edge_attr_list: list[torch.Tensor] = []
    batch_idx_list: list[torch.Tensor] = []

    node_offset = 0
    for graph_idx, g in enumerate(graphs):
        n_nodes = g.node_feats.shape[0]
        node_feats_list.append(g.node_feats)
        node_weights_list.append(g.node_weights)
        edge_index_list.append(g.edge_index + node_offset)
        edge_attr_list.append(g.edge_attr)
        batch_idx_list.append(torch.full((n_nodes,), graph_idx, dtype=torch.long))
        node_offset += n_nodes

    return BatchedGraph(
        node_feats=torch.cat(node_feats_list, dim=0),
        node_weights=torch.cat(node_weights_list, dim=0),
        edge_index=torch.cat(edge_index_list, dim=1),
        edge_attr=torch.cat(edge_attr_list, dim=0),
        batch_index=torch.cat(batch_idx_list, dim=0),
        num_graphs=len(graphs),
    )
