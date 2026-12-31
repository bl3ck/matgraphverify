# MatPhysBench and Multi-Vendor Benchmark Report

Summary of verified results from `reports/paper_suite_results.json`, `reports/llm_judge_multi_v1.json`, `reports/llm_judge_multi_real.json`, and `reports/hybrid_cascade_results.json`.

Datasets:
- **MatPhysBench v1:** `93,766` valid NIST JARVIS-DFT 3D crystals plus `2,069` Argonne Foundry-ML experimental band gaps, split with zero reduced-formula overlap (`74,746` train, `9,557` calibration, `9,463` test; `720` test cases per seed across seeds `{42, 7, 13}`).
- **MatPhysBench-Real:** `154` audited claims extracted from `22` open-access arXiv `cond-mat.mtrl-sci` papers (`108` clean, `46` errors).

## 1. Held-Out Property Prediction Error (3-Seed Test MAE)

| Predictor | Input | Band Gap (eV) | Formation Energy (eV/atom) | Bulk Modulus (GPa) | Density (g/cm^3) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Composition Ridge | Formula | `0.6996 +/- 0.0118` | `0.4041 +/- 0.0057` | `32.67 +/- 0.25` | `0.7853 +/- 0.0089` |
| `CrystalPlausibilityGNN` (Formula) | Formula | `0.4432 +/- 0.0195` | `0.2366 +/- 0.0034` | `19.51 +/- 0.35` | `0.4669 +/- 0.0053` |
| CrabNet | Formula | `0.3587 +/- 0.0105` | `0.1260 +/- 0.0047` | `15.99 +/- 0.42` | `0.2941 +/- 0.0050` |
| **`CrystalPlausibilityGNN` (3D Crystal)** | **3D Graph** | **`0.3122 +/- 0.0070`** | **`0.1092 +/- 0.0031`** | **`11.00 +/- 0.12`** | **`0.1227 +/- 0.0015`** |

Empirical `95%` conformal coverage on seed-42 unseen test formulas lands at `94.80%` (band gap, `n=9,463`), `94.95%` (formation energy, `n=9,463`), `94.15%` (bulk modulus, `n=3,177`), `95.53%` (density, `n=9,463`), and `93.89%` (experimental band gaps, `n=524`).

## 2. Verification Detection (3-Seed Mean +/- Std, 720 Cases/Seed)

| Variant | Input | AUROC | AUPRC | F1 | Recall | FAR (missed, lower is better) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Rules Only (Formula) | Formula | `0.7180 +/- 0.0016` | `0.6796 +/- 0.0037` | `0.6120 +/- 0.0016` | `44.7%` | `55.3%` |
| Composition Ridge Only | Formula | `0.7788 +/- 0.0096` | `0.8296 +/- 0.0128` | `0.6818 +/- 0.0118` | `55.5%` | `44.5%` |
| CrabNet Only | Formula | `0.7821 +/- 0.0092` | `0.8409 +/- 0.0085` | `0.7529 +/- 0.0099` | `64.3%` | `35.7%` |
| GNN Only (Formula) | Formula | `0.7849 +/- 0.0148` | `0.8449 +/- 0.0132` | `0.7289 +/- 0.0060` | `60.6%` | `39.4%` |
| Composition Ridge + Rules | Formula | `0.9551 +/- 0.0075` | `0.9429 +/- 0.0105` | `0.8408 +/- 0.0057` | `78.6%` | `21.4%` |
| CrabNet + Rules | Formula | `0.9622 +/- 0.0059` | `0.9581 +/- 0.0069` | **`0.9000 +/- 0.0064`** | **`88.1%`** | **`11.9%`** |
| **MatGraphVerify (Formula + Rules)** | Formula | **`0.9664 +/- 0.0101`** | **`0.9589 +/- 0.0104`** | `0.8820 +/- 0.0058` | `84.5%` | `15.5%` |
| Rules Only (3D) | 3D + Rules | `0.7665 +/- 0.0048` | `0.7333 +/- 0.0072` | `0.6983 +/- 0.0072` | `54.4%` | `45.6%` |
| GNN Only (3D) | 3D Graph | `0.7716 +/- 0.0098` | `0.8384 +/- 0.0063` | `0.7197 +/- 0.0176` | `60.2%` | `39.8%` |
| **MatGraphVerify (Full 3D + Rules)** | **3D + Rules** | **`0.9827 +/- 0.0032`** | **`0.9762 +/- 0.0053`** | **`0.9030 +/- 0.0119`** | **`89.3%`** | **`10.7%`** |

### Conformal Operating Points (Seed 42, `n=720`)

| Strictness `alpha` | Clean FPR (lower is better) | Recall | Precision | F1 | FAR (lower is better) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0.20` | `14.3%` | **`97.8%`** | `84.6%` | `0.9072` | **`2.2%`** |
| `0.10` | `12.3%` | `95.9%` | `86.2%` | **`0.9083`** | `4.1%` |
| `0.05` | `7.3%` | `90.0%` | `90.9%` | `0.9042` | `10.0%` |
| `0.01` | **`2.0%`** | `83.8%` | **`97.1%`** | `0.8993` | `16.3%` |

## 3. Closed-Loop Pass@2 Extraction Recovery

- **Controlled excerpts (`n=240`):** Pass@1 to Pass@2 accuracy jumps from **`33.3%` to `89.6%` (`+56.3 pp`)** with **`0.0%`** loss on `80/80` clean passages (`100%` on `dropped_si_prefix` and `row_swap`, `72.5%` on `stoich_ocr`, `65.0%` on `fidelity_omission`).
- **MatPhysBench-Real (`n=154` across `22` arXiv papers):** Exact accuracy improves from **`70.1%` to `72.1%` (`+2.0 pp`)** with `96.3%` clean preservation and `44` off-topic skips.

## 4. Multi-Vendor LLM Judges and Hybrid Cascades

### MatPhysBench v1 (Seed 42, `n=720`)

| Verifier / Policy | Vendor / Routing | AUROC | F1 | Recall | Clean FPR | FAR | Latency (ms) | Cost / 1k |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MatGraphVerify (`alpha=0.05`)** | Local | **`0.9803`** | `0.9042` | `90.0%` | `7.3%` | `10.0%` | **`3.7`** | **`$0.000`** |
| `gemini-3.5-flash-lite` | Google | `0.8947` | `0.8576` | `82.8%` | `8.3%` | `17.2%` | `835.7` | `$0.065` |
| `gemini-3.8-flash` | Google | `0.9795` | **`0.9521`** | **`96.3%`** | **`4.8%`** | **`3.8%`** | `5,126.5` | `$0.567` |
| `gpt-6-luna` | OpenAI | `0.9770` | `0.9134` | `95.6%` | `11.0%` | `4.4%` | `4,290.6` | `$0.238` |
| `claude-haiku-5-5` | Anthropic | `0.9622` | `0.8663` | `93.1%` | `17.5%` | `6.9%` | `3,055.8` | `$0.297` |
| `Det-Lock + gemini-3.8-flash` | Hybrid (`76.0%` LLM) | **`0.9860`** | **`0.9521`** | `96.3%` | `4.8%` | `3.8%` | `4,046.2` | `$0.431` |
| `Flag-Esc. + gpt-6-luna` | Hybrid (`20.0%` LLM) | `0.9843` | `0.9127` | `86.6%` | **`2.5%`** | `13.4%` | `932.6` | `$0.048` |

### MatPhysBench-Real (`22` arXiv PDFs, `n=154`)

| Verifier / Policy | Vendor / Routing | AUROC | F1 | Recall | Clean FPR | FAR | Latency (ms) | Cost / 1k |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MatGraphVerify (`alpha=0.05`)** | Local | `0.8135` | `0.6179` | `82.6%` | `36.1%` | `17.4%` | **`2.0`** | **`$0.000`** |
| **MatGraphVerify (`alpha=0.01`)** | Local | `0.8135` | `0.7347` | `78.3%` | `14.8%` | `21.7%` | **`1.0`** | **`$0.000`** |
| `gemini-3.5-flash-lite` | Google | `0.8091` | `0.6364` | `60.9%` | `13.0%` | `39.1%` | `807.8` | `$0.068` |
| `gemma-4-31b-it` | Google (open) | `0.8287` | `0.7692` | `76.1%` | `9.3%` | `23.9%` | `16,635.8` | `$0.000` |
| `gemini-3.8-flash` | Google | `0.9097` | `0.8132` | `80.4%` | `7.4%` | `19.6%` | `4,577.8` | `$0.571` |
| `gemini-3.1-pro-preview` | Google | `0.9026` | `0.7527` | `76.1%` | `11.1%` | `23.9%` | `6,120.3` | `$1.631` |
| `gemini-4-neon` | Google | `0.9349` | `0.7959` | `84.8%` | `12.0%` | `15.2%` | `12,964.6` | `$3.212` |
| `gpt-6-luna` | OpenAI | `0.8988` | `0.7451` | `82.6%` | `16.7%` | `17.4%` | `3,551.8` | `$0.206` |
| `gpt-6.2-sol` | OpenAI | `0.9152` | `0.7308` | `82.6%` | `18.5%` | `17.4%` | `2,796.2` | `$1.927` |
| `claude-haiku-5-5` | Anthropic | `0.8811` | `0.6857` | `78.3%` | `21.3%` | `21.7%` | `3,116.2` | `$0.305` |
| `claude-sonnet-5-6` | Anthropic | `0.9187` | `0.7551` | `80.4%` | `13.9%` | `19.6%` | `3,194.5` | `$4.727` |
| **`Det-Lock + gemini-3.8-flash`** | **Hybrid (`79.9%` LLM)** | **`0.9788`** | **`0.9091`** | **`97.8%`** | `7.4%` | **`2.2%`** | `3,730.0` | `$0.456` |
| **`Issue-Esc. + gemini-3.8-flash`** | **Hybrid (`39.6%` LLM)** | `0.9174` | `0.9011` | `89.1%` | **`3.7%`** | `10.9%` | `1,923.6` | `$0.226` |
| **`Flag-Esc. + gemini-3.8-flash`** | **Hybrid (`29.9%` LLM)** | `0.8831` | `0.8506` | `80.4%` | **`3.7%`** | `19.6%` | `1,526.8` | `$0.171` |
| **`Det-Lock + claude-sonnet-5-6`** | **Hybrid (`79.9%` LLM)** | **`0.9868`** | `0.8491` | **`97.8%`** | `13.9%` | **`2.2%`** | `2,635.6` | `$3.775` |
