"""Loaders and zero-leakage composition-grouped splits for NIST JARVIS & Foundry datasets."""

from __future__ import annotations

import json
import math
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pymatgen.core import Composition, Lattice, Structure

from matgraphverify.schemas import PropertyType


@dataclass
class JarvisSample:
    """Crystal structure and multi-property targets from NIST JARVIS-DFT."""

    jid: str
    formula: str
    reduced_formula: str
    structure: Structure
    targets: dict[PropertyType, float]
    hse_gap: float | None = None
    mbj_gap: float | None = None
    spg_symbol: str | None = None


@dataclass
class ExpBandGapSample:
    """Experimental band gap record from Foundry-ML / JARVIS."""

    sample_id: str
    composition_str: str
    reduced_formula: str
    exp_gap: float


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        stripped = val.strip().lower()
        if not stripped or stripped in {"na", "nan", "none", "null"}:
            return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def jarvis_atoms_to_structure(atoms: dict[str, Any]) -> Structure:
    """Convert a JARVIS ``atoms`` dictionary into a ``pymatgen.Structure``."""
    lattice = Lattice(atoms["lattice_mat"])
    return Structure(
        lattice=lattice,
        species=atoms["elements"],
        coords=atoms["coords"],
        coords_are_cartesian=bool(atoms.get("cartesian", True)),
    )


def _load_jarvis_json_entries(
    raw_dir: Path,
    dataset_name: str,
    zip_filename: str,
) -> list[dict[str, Any]]:
    zip_path = raw_dir / zip_filename
    if zip_path.exists():
        json_name = zip_filename[:-4] if zip_filename.endswith(".zip") else zip_filename
        with zipfile.ZipFile(zip_path) as zf:
            return json.loads(zf.read(json_name))
    from jarvis.db.figshare import data as jarvis_data

    raw_dir.mkdir(parents=True, exist_ok=True)
    return jarvis_data(dataset_name, store_dir=str(raw_dir))


def load_jarvis_dft_3d(
    raw_dir: Path,
    max_samples: int | None = None,
    max_sites: int = 64,
    seed: int = 42,
) -> list[JarvisSample]:
    """Load NIST JARVIS-DFT ``dft_3d`` crystal records with physical target properties."""
    entries = _load_jarvis_json_entries(raw_dir, "dft_3d", "jdft_3d-9-24-2025.json.zip")
    rng = random.Random(seed)
    indices = list(range(len(entries)))
    rng.shuffle(indices)

    samples: list[JarvisSample] = []
    for idx in indices:
        entry = entries[idx]
        atoms = entry.get("atoms")
        if not atoms or len(atoms.get("elements", ())) == 0 or len(atoms["elements"]) > max_sites:
            continue
        try:
            struct = jarvis_atoms_to_structure(atoms)
            if any(site.specie.Z > 95 for site in struct):
                continue
        except Exception:
            continue

        targets: dict[PropertyType, float] = {}
        bg = _safe_float(entry.get("optb88vdw_bandgap"))
        if bg is not None and 0.0 <= bg <= 20.0:
            targets[PropertyType.BAND_GAP] = bg
        fe = _safe_float(entry.get("formation_energy_peratom"))
        if fe is not None and -15.0 <= fe <= 5.0:
            targets[PropertyType.FORMATION_ENERGY] = fe
        bm = _safe_float(entry.get("bulk_modulus_kv"))
        if bm is not None and 0.5 <= bm <= 1000.0:
            targets[PropertyType.BULK_MODULUS] = bm
        dens = _safe_float(entry.get("density"))
        if dens is not None and 0.05 <= dens <= 25.0:
            targets[PropertyType.DENSITY] = dens
        elif struct.density > 0:
            targets[PropertyType.DENSITY] = float(struct.density)

        if not targets:
            continue

        hse = _safe_float(entry.get("hse_gap"))
        if hse is not None and not (0.0 <= hse <= 20.0):
            hse = None
        mbj = _safe_float(entry.get("mbj_bandgap"))
        if mbj is not None and not (0.0 <= mbj <= 20.0):
            mbj = None

        samples.append(
            JarvisSample(
                jid=str(entry.get("jid", f"jarvis-{idx}")),
                formula=str(entry.get("formula", struct.composition.formula)),
                reduced_formula=struct.composition.reduced_formula,
                structure=struct,
                targets=targets,
                hse_gap=hse,
                mbj_gap=mbj,
                spg_symbol=entry.get("spg_symbol"),
            )
        )
        if max_samples is not None and len(samples) >= max_samples:
            break

    return samples


def load_foundry_exp_bandgaps(raw_dir: Path) -> list[ExpBandGapSample]:
    """Load experimental band gap records from ``foundry_ml_exp_bandgaps``."""
    entries = _load_jarvis_json_entries(
        raw_dir, "foundry_ml_exp_bandgaps", "foundry_ml_exp_bandgaps.json.zip"
    )
    samples: list[ExpBandGapSample] = []
    for idx, entry in enumerate(entries):
        gap = _safe_float(entry.get("exp_gap"))
        comp_str = str(entry.get("composition", "")).strip()
        if gap is None or not (0.0 <= gap <= 20.0) or not comp_str:
            continue
        try:
            comp = Composition(comp_str)
            if len(comp) == 0 or any(el.Z > 95 for el in comp.elements):
                continue
        except Exception:
            continue
        samples.append(
            ExpBandGapSample(
                sample_id=str(entry.get("id", f"exp-{idx}")),
                composition_str=comp_str,
                reduced_formula=comp.reduced_formula,
                exp_gap=gap,
            )
        )
    return samples


def split_by_reduced_formula(
    samples: list[JarvisSample],
    train_frac: float = 0.8,
    cal_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[JarvisSample], list[JarvisSample], list[JarvisSample]]:
    """Split samples into ``(train, cal, test)`` with zero shared ``reduced_formula``."""
    unique_formulas = sorted({s.reduced_formula for s in samples})
    rng = random.Random(seed)
    rng.shuffle(unique_formulas)

    n_total = len(unique_formulas)
    n_train = int(n_total * train_frac)
    n_cal = int(n_total * cal_frac)

    train_formulas = set(unique_formulas[:n_train])
    cal_formulas = set(unique_formulas[n_train : n_train + n_cal])

    train_set: list[JarvisSample] = []
    cal_set: list[JarvisSample] = []
    test_set: list[JarvisSample] = []
    for s in samples:
        if s.reduced_formula in train_formulas:
            train_set.append(s)
        elif s.reduced_formula in cal_formulas:
            cal_set.append(s)
        else:
            test_set.append(s)
    return train_set, cal_set, test_set
