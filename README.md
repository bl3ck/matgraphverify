# MatGraphVerify & MatPhysBench

**MatGraphVerify** is a neuro-symbolic and Graph Neural Network (GNN) plausibility verification engine for automated materials-science literature extraction. Rather than trusting unverified LLM/PDF JSON outputs, it pairs deterministic physical/chemical validation (`pint`, `pymatgen`, `rdkit`) with a heteroscedastic crystal GNN calibrated via fidelity-conditioned split-conformal intervals, and emits diagnostic feedback prompts for closed-loop extractor correction.

**MatPhysBench v1** is the companion benchmark suite constructed from held-out public inorganic crystal records (NIST JARVIS-DFT and Foundry-ML experimental band gaps) across four literature-extraction failure modes:
1. **Unit-scale & dimension errors** (`meV` vs `eV`, `kg/m^3` vs `g/cm^3`, incompatible units)
2. **Table row/polymorph swaps** (plausible formula, wrong numerical value misattributed from another material)
3. **Stoichiometry & valence errors** (invalid symbols, unbalanced valence/metallization contradictions)
4. **Method-fidelity conflation** (e.g., DFT-PBE vs experimental band gaps)

## Architecture

1. **Canonical Provenance Schema (`src/matgraphverify/schemas.py`):** Typed `ExtractedRecord`, `ValidationIssue`, and `VerificationResult` schemas (`material_name`, `formula` / `smiles`, `structure_dict`, `property_type`, `value`, `unit`, `method_fidelity`, `source_span`).
2. **Unit & Bounds Normalizer (`src/matgraphverify/units.py`):** Dimensionality checking and SI/domain unit conversion via `pint`, plus hard physical bounds.
3. **Chemical & Structural Resolver (`src/matgraphverify/chemistry.py`):** Composition, `DummySpecies` rejection, oxidation-state/charge-balance analysis, and crystal density consistency via `pymatgen`; organic SMILES sanitization via `rdkit`.
4. **Crystal & Composition Graph Builder (`src/matgraphverify/graph.py`) & GNN (`src/matgraphverify/gnn.py`):** Multi-task CGCNN-style message-passing network predicting Gaussian `(mu, sigma)` over four properties (`band_gap`, `formation_energy_per_atom`, `bulk_modulus`, `density`) with `FidelityConformalCalibrator` (including affine DFT-PBE -> experimental gap shift calibration) and safe `weights_only=True` checkpoints.
5. **Verifier & Closed-Loop Feedback (`src/matgraphverify/verifier.py`):** Orchestrates rules + calibrated GNN scoring (`MatGraphVerifier`) and generates targeted self-correction hypotheses (`build_feedback_prompt`).

## Quickstart

Create or activate the virtual environment and run tests/lint:

```bash
cd projects/matgraphverify
MPLCONFIGDIR=/tmp/mpl .venv/bin/pytest -v
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```

Train on NIST JARVIS-DFT + Foundry-ML experimental band gaps and evaluate `MatPhysBench v1`:

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify train-benchmark \
  --max-samples 12000 \
  --epochs 20 \
  --batch-size 64 \
  --max-bench-clean 300
```

Verify a single extracted JSON record against the trained checkpoint:

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify verify sample.json \
  --checkpoint-dir artifacts/checkpoint
```

Launch the interactive web UI (`Live Verifier Workbench`, `MatPhysBench v1 Explorer`, and `Conformal Calibration` dashboard):

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify serve --port 8765
```

Run the full-dataset 3-seed evaluation suite (`93,766` NIST JARVIS-DFT crystals + Foundry-ML), modality ablation, conformal coverage checks, closed-loop benchmark, and publication figures (`paper/main.tex` & `paper/figures/`):

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify paper-eval \
  --epochs 16 \
  --batch-size 256 \
  --max-bench-clean 400 \
  --seeds 42 7 13
```

## Benchmark Results (Full NIST JARVIS-DFT + Foundry-ML)

Three-seed evaluation (`720` held-out cases/seed = `400` clean + `320` corrupted across seeds `42, 7, 13`) with zero reduced-formula overlap (see [matphysbench_v1_report.md](reports/matphysbench_v1_report.md) and [paper/main.tex](paper/main.tex)):

| Variant | AUROC | AUPRC | F1 | Recall | FAR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rules_only` (3-seed) | `0.7682 ± 0.0029` | `0.7425 ± 0.0033` | `0.6983 ± 0.0050` | `0.5365 ± 0.0059` | `0.4635 ± 0.0059` |
| `gnn_only` (3-seed) | `0.7716 ± 0.0098` | `0.8384 ± 0.0063` | `0.7197 ± 0.0176` | `0.6021 ± 0.0198` | `0.3979 ± 0.0198` |
| **`matgraphverify` (3-seed)** | **`0.9880 ± 0.0021`** | **`0.9848 ± 0.0024`** | **`0.9086 ± 0.0144`** | **`0.8917 ± 0.0212`** | **`0.1083 ± 0.0212`** |
| `matgraphverify` (`formula_only`, seed 42) | `0.9569` | `0.9572` | `0.8694` | `0.8219` | `0.1781` |

- **Closed-loop extraction uplift (`n = 240` literature excerpts):** Pass@1 → Pass@2 accuracy rises from **33.3% → 82.5% (+49.2 pp)** with **0.0%** clean degradation.
- **Empirical 95% split-conformal coverage:** `94.8%` (`band_gap:dft_pbe`), `95.0%` (`formation_energy_per_atom`), `94.2%` (`bulk_modulus`), `95.5%` (`density`), and `93.9%` (`band_gap:experimental`).
