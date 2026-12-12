# MatPhysBench v1 & Full-Dataset Paper Suite Report

Generated from `projects/matgraphverify/reports/paper_suite_results.json` using all valid NIST JARVIS-DFT 3D crystals (`93,766` valid structures out of `93,902` entries) and `2,069` Foundry-ML experimental band gaps with zero reduced-formula overlap across train (`74,746`), calibration (`9,557`), and held-out test (`9,463`) splits.

## 1. Training, Calibration & Standard Composition-Ridge Baseline (Seed 42)

Command:
```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify paper-eval \
  --epochs 16 \
  --batch-size 256 \
  --max-bench-clean 400 \
  --seeds 42 7 13
```

| Property | Canonical Unit | Composition-Ridge Test MAE | CrystalPlausibilityGNN Test MAE | 95% Empirical Coverage (`n_test`) |
| :--- | :--- | ---: | ---: | ---: |
| `band_gap` (`dft_pbe`) | `eV` | 0.6871 | **0.3113** | 94.80% (`9,463`) |
| `formation_energy_per_atom` | `eV/atom` | 0.4009 | **0.1066** | 94.95% (`9,463`) |
| `bulk_modulus` | `GPa` | 32.4011 | **10.8895** | 94.15% (`3,177`) |
| `density` | `g/cm^3` | 0.7758 | **0.1249** | 95.53% (`9,463`) |
| `band_gap` (`experimental`) | `eV` | — | Two-Regime Calibrated | 93.89% (`524`) |

### Two-Regime Cross-Fidelity Calibration (`band_gap:experimental`, `split_threshold = 0.25 eV`)
- **Low regime (`y_pred < 0.25 eV`):** `scale = 0.500`, `bias = 1.346`, `residual_quantile = 11.719` (`n = 55`)
- **High regime (`y_pred >= 0.25 eV`):** `scale = 1.012`, `bias = 1.296`, `residual_quantile = 2.672` (`n = 322`)

## 2. Three-Seed Ablation & Baseline Comparison (`720` Cases/Seed, Seeds `42, 7, 13`)

| System Variant | AUROC | AUPRC | F1 | Recall | Clean FPR | FAR (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `composition_ridge_only` (s42) | 0.6909 | 0.7535 | 0.6485 | 55.6% | 12.8% | 44.4% |
| `rules_only` (3-seed) | `0.7665 ± 0.0048` | `0.7333 ± 0.0072` | `0.6983 ± 0.0072` | `54.4% ± 0.7%` | `1.1% ± 0.3%` | `45.6% ± 0.7%` |
| `gnn_only` (3-seed) | `0.7716 ± 0.0098` | `0.8384 ± 0.0063` | `0.7197 ± 0.0176` | `60.2% ± 2.0%` | `5.7% ± 0.7%` | `39.8% ± 2.0%` |
| `composition_ridge_plus_rules` (s42) | 0.9096 | 0.9103 | 0.8354 | 84.1% | 13.8% | 15.9% |
| **`matgraphverify` (3-seed)** | **`0.9827 ± 0.0032`** | **`0.9762 ± 0.0053`** | **`0.9030 ± 0.0119`** | **`89.3% ± 2.0%`** | **`6.8% ± 0.4%`** | **`10.7% ± 2.0%`** |

### Conformal Operating-Point Trade-Off (Seed 42, `n = 720`)

| Strictness `α` | Nominal Coverage | Clean FPR (↓) | Recall | Precision | F1 | FAR (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 80% | 14.3% | **97.8%** | 84.6% | 0.9072 | **2.2%** |
| `0.10` | 90% | 12.3% | 95.9% | 86.2% | **0.9083** | 4.1% |
| `0.05` | 95% | 7.3% | 90.0% | 90.9% | 0.9042 | 10.0% |
| `0.01` | 99% | **2.0%** | 83.8% | **97.1%** | 0.8993 | 16.3% |

## 3. Closed-Loop Literature Extraction Uplift (`n = 240` Held-Out Excerpts)

- **Overall Pass@1 → Pass@2 accuracy:** **33.3% → 89.6% (+56.3 pp)**
- **Clean preservation rate:** **100.0%** (`80/80`, `0.0%` degradation)
- **Mode breakdown:** `dropped_si_prefix` `0% → 100.0%` (`40/40`), `row_swap` `0% → 100.0%` (`40/40`), `stoich_ocr` `0% → 72.5%` (`29/40`), `fidelity_omission` `0% → 65.0%` (`26/40`).
