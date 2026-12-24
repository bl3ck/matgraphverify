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
make setup
make check
```

Launch the interactive Workbench (**Live PDF Drop & Pass@2 Retry**, **Batch Audit**, **Benchmarks**, **Calibration**):

```bash
make serve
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
- **Gemini `3.5-flash-lite` LLM-as-Judge Comparison (`MatPhysBench v1`, `n = 720`):** `MatGraphVerify` achieves **`0.9803` vs. `0.9069` AUROC**, **`0.9042` vs. `0.8707` F1**, **`97.5%` vs. `41.3%` row-swap recall**, and **`10.0%` vs. `16.9%` FAR** while running **`~260x` faster** (`3.34 ms` vs. `867.7 ms`) at `$0.00` marginal API cost (`$0.065/1k` for Gemini).
- **`MatPhysBench-Real` (`154` Audited Claims Across `22` Open-Access arXiv PDFs):** `MatGraphVerify` reaches **`0.8135` vs. `0.7890` AUROC** and **`82.61%` vs. `58.70%` error recall** (`17.39%` vs. `41.30%` FAR, `1.85 ms` vs. `864.4 ms`, `~467x` faster) over Gemini `3.5-flash-lite` judge, achieving `100%` (`5/5`) `formula_ocr` recovery, `50%` (`2/4`) `symbolic_formula` recovery, `96.3%` clean preservation, and `44` intentional Pass@2 abstentions.
- **Live Paper PDF Drag-and-Drop:** Upload any scientific `.pdf` directly in **Paper & Batch Audit** (`POST /api/verify-pdf`) to extract candidate measurements (`pypdf` offline parser or live OpenAI/Gemini API), inspect physical bounds, and trigger one-click **Pass@2** retry (`POST /api/retry-pdf-item`).

## Live LLM Judge & Real-Paper CLI Commands

Configure `GEMINI_API_KEY` (or `OPENAI_API_KEY`) in a gitignored `.env` file (see [`.env.example`](.env.example)), then run:

```bash
# Head-to-head LLM-as-judge baseline on MatPhysBench v1
make llm-judge-gemini

# Batch extract, merge ground truth, evaluate, and benchmark real arXiv PDFs
.venv/bin/matgraphverify real-bench-collect --manifest data/matphysbench_real/manifest.txt --provider gemini --skip-errors
.venv/bin/matgraphverify real-bench-eval --claims-jsonl reports/matphysbench_real_claims.jsonl
.venv/bin/matgraphverify llm-judge-eval --input reports/matphysbench_real_claims.jsonl --provider gemini --include-source-span --output-json reports/llm_judge_real_results.json
```

## Contributing & Security

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to open Discussions, Bug Reports, or Feature Proposals before creating PRs. For security vulnerabilities, please follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

