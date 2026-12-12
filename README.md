# MatGraphVerify & MatPhysBench

**MatGraphVerify** is a neuro-symbolic and split-conformal Graph Neural Network (GNN) plausibility verification engine for automated materials-science literature extraction. Rather than trusting unverified LLM/PDF JSON outputs, it pairs deterministic physical and chemical invariants (`pint`, `pymatgen`, `rdkit`) with a multi-task heteroscedastic `CrystalPlausibilityGNN` calibrated via two-regime fidelity-conditioned conformal intervals, and emits diagnostic prompts for closed-loop self-correction.

**MatPhysBench v1** evaluates extraction verifiers across held-out public inorganic crystal records (`93,766` NIST JARVIS-DFT structures and `2,069` Foundry-ML experimental band gaps with zero reduced-formula overlap) under four failure modes:
1. **Unit-scale & dimension errors** (`meV` vs `eV`, `kg/m^3` vs `g/cm^3`, incompatible dimensions)
2. **Table row / polymorph swaps** (plausible formula paired with an adjacent table row's numeric value)
3. **Stoichiometry & valence errors** (invalid species, fixed-valence ionic charge imbalances, density contradictions)
4. **Method-fidelity conflation** (e.g., DFT-PBE vs. experimental optical band gaps)

## Quickstart

```bash
cd projects/matgraphverify
MPLCONFIGDIR=/tmp/mpl .venv/bin/pytest -v
.venv/bin/ruff check src tests
```

Launch the interactive Workbench (**Live PDF Drop & Pass@2 Retry**, **Batch Audit**, **Benchmarks**, **Calibration**):

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify serve --port 8765
```

Run the full-dataset 3-seed evaluation suite (`93,766` NIST JARVIS-DFT crystals + Foundry-ML) and generate figures (`paper/figures/`):

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify paper-eval \
  --epochs 16 \
  --batch-size 256 \
  --max-bench-clean 400 \
  --seeds 42 7 13
```

## Benchmark Summary (Full NIST JARVIS-DFT + Foundry-ML)

Evaluated across `3` seeds (`720` cases/seed = `400` clean + `320` corrupted; see [matphysbench_v1_report.md](reports/matphysbench_v1_report.md) and [paper/main.tex](paper/main.tex)):

- **3-Seed AUROC / F1:** **`0.9827 ± 0.0032` AUROC**, **`0.9030 ± 0.0119` F1**, **`89.3%` Recall**, **`10.7%` FAR** (vs. `39.8%` `gnn_only`, `45.6%` `rules_only`).
- **Standard ML Baseline (`CompositionRidge`):** `CrystalPlausibilityGNN` cuts held-out test MAE by **2.2×–6.2×** (`0.3113 eV` vs `0.6871 eV` band gap; `0.1066` vs `0.4009 eV/atom` formation energy; `10.89` vs `32.40 GPa` bulk modulus; `0.1249` vs `0.7758 g/cm^3` density) and lifts overall detection from `0.9096` AUROC (`CompositionRidge + Rules`) to **`0.9827 ± 0.0032`**.
- **Strict Operating Point (`α = 0.01`):** **`2.0%` Clean FPR**, **`97.1%` Precision**, **`83.8%` Recall**.
- **Closed-Loop Uplift (`n = 240` excerpts):** Pass@1 → Pass@2 accuracy rises from **`33.3% → 89.6% (+56.3 pp)`** (`100%` on `dropped_si_prefix` & `row_swap`, `72.5%` on `stoich_ocr`, `65.0%` on `fidelity_omission`, **`0.0%`** clean degradation).
- **Live Paper PDF Drag-and-Drop:** Upload any scientific `.pdf` directly in **Paper & Batch Audit** (`POST /api/verify-pdf`) to extract candidate measurements (`pypdf` offline parser or live OpenAI-compatible LLM), inspect physical bounds, and trigger one-click **Pass@2** retry (`POST /api/retry-pdf-item`).
