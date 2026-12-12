# MatPhysBench v1 & Full-Dataset Paper Suite Report

Generated from `projects/matgraphverify/reports/paper_suite_results.json` using all valid NIST JARVIS-DFT 3D crystals (`93,766` valid structures out of `93,902` entries) and `2,069` Foundry-ML experimental band gaps with zero reduced-formula overlap across train (`74,746`), calibration (`9,557`), and held-out test (`9,463`) splits.

## 1. Full-Dataset Training & Two-Regime Conformal Calibration (Seed 42)

Command:
```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify paper-eval \
  --epochs 16 \
  --batch-size 256 \
  --max-bench-clean 400 \
  --seeds 42 7 13
```

- **Disjoint Formula Split:** `74,746` train / `9,557` calibration / `9,463` held-out test (`train_loss_final = -1.6745`)

| Property | Canonical Unit | Cal MAE (`n_cal`) | 95% Empirical Coverage (`n_test`) | Mean Width |
| :--- | :--- | ---: | ---: | ---: |
| `band_gap` (`dft_pbe`) | `eV` | 0.3104 (`9,557`) | 94.80% (`9,463`) | 1.0664 eV |
| `formation_energy_per_atom` | `eV/atom` | 0.1069 (`9,557`) | 94.95% (`9,463`) | 0.5473 eV/atom |
| `bulk_modulus` | `GPa` | 10.6208 (`3,239`) | 94.15% (`3,177`) | 57.9636 GPa |
| `density` | `g/cm^3` | 0.1282 (`9,557`) | 95.53% (`9,463`) | 0.6616 g/cm^3 |
| `band_gap` (`experimental`) | `eV` | — (`377` two-regime) | 93.89% (`524`) | 4.8616 eV |

### Two-Regime Cross-Fidelity Calibration (`band_gap:experimental`, `split_threshold = 0.25 eV`)
- **Low regime (`y_pred < 0.25 eV`):** `scale = 0.500`, `bias = 1.346`, `residual_quantile = 11.719` (`n = 55`)
- **High regime (`y_pred >= 0.25 eV`):** `scale = 1.012`, `bias = 1.296`, `residual_quantile = 2.672` (`n = 322`)

## 2. Three-Seed Ablation Summary (`720` Cases/Seed, Seeds `42, 7, 13`)

| System Variant | AUROC | AUPRC | F1 | Recall | FAR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rules_only` | `0.7682 ± 0.0029` | `0.7425 ± 0.0033` | `0.6983 ± 0.0050` | `0.5365 ± 0.0059` | `0.4635 ± 0.0059` |
| `gnn_only` | `0.7716 ± 0.0098` | `0.8384 ± 0.0063` | `0.7197 ± 0.0176` | `0.6021 ± 0.0198` | `0.3979 ± 0.0198` |
| **`matgraphverify`** | **`0.9880 ± 0.0021`** | **`0.9848 ± 0.0024`** | **`0.9086 ± 0.0144`** | **`0.8917 ± 0.0212`** | **`0.1083 ± 0.0212`** |

### Modality Ablation (Seed 42, `n = 720`: `400` Clean + `320` Corrupted)

| Modality | AUROC | AUPRC | F1 | Recall | Row Swap Recall | Stoichiometry Recall | Fidelity Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `formula_only` (no 3D crystal) | 0.9569 | 0.9572 | 0.8694 | 82.2% | 90.0% | 86.3% | 52.5% |
| **`with_3d_structure` (full)** | **0.9851** | **0.9823** | **0.9100** | **90.0%** | **97.5%** | **100.0%** | **62.5%** |

## 3. Closed-Loop Literature Extraction Uplift (`n = 240` Held-Out Excerpts)

- **Overall Pass@1 → Pass@2 accuracy:** **33.3% → 82.5% (+49.2 pp)**
- **Clean preservation rate:** **100.0%** (`80/80`, `0.0%` degradation)
- **Mode breakdown:** `dropped_si_prefix` `0% → 100.0%` (`40/40`), `row_swap` `0% → 100.0%` (`40/40`), `fidelity_omission` `0% → 65.0%` (`26/40`), `stoich_ocr` `0% → 30.0%` (`12/40`).
