# MatGraphVerify and MatPhysBench

[![PyPI version](https://img.shields.io/pypi/v/matgraphverify.svg)](https://pypi.org/project/matgraphverify/)
[![Release](https://img.shields.io/github/v/release/bl3ck/matgraphverify)](https://github.com/bl3ck/matgraphverify/releases)
[![CI](https://github.com/bl3ck/matgraphverify/actions/workflows/ci-release.yml/badge.svg)](https://github.com/bl3ck/matgraphverify/actions/workflows/ci-release.yml)

**MatGraphVerify** checks materials-property numbers pulled from scientific papers before they go into datasets or models. Language models can extract neat JSON that still hides quiet physical mistakes. MatGraphVerify pairs unit and chemistry rules (`pint`, `pymatgen`, `RDKit`) with a calibrated crystal graph neural network (`CrystalPlausibilityGNN`), checks computational vs. experimental ranges separately, and gives the extractor clear hints for a second look (**Pass@2**).

It catches four common extraction errors:
1. **Unit and scale slips:** Dropped SI prefixes such as `1120 meV` read as `1120 eV`, or density written in `kg/m^3` instead of `g/cm^3`.
2. **Broken formulas:** OCR typos such as `Mg2O3` or stray text tokens that break charge balance or crystal density.
3. **Table row swaps:** Valid formulas paired with numbers copied from a neighboring row (such as assigning diamond's bulk modulus to `NaCl`).
4. **Method mix-ups:** Computational DFT-PBE values labeled as experimental measurements.

## Installation

Install from [PyPI](https://pypi.org/project/matgraphverify/):

```bash
pip install matgraphverify
```

Start the local web workbench (**Workspace**, **Paper Audit** with PDF drag-and-drop and Pass@2 retry, **Benchmarks**, **Calibration**) or verify records from the CLI:

```bash
matgraphverify --help
matgraphverify serve
```

### From Source (Development and Benchmarks)

```bash
git clone https://github.com/bl3ck/matgraphverify.git
cd matgraphverify
make setup
make check
make serve
```

Run the full 3-seed benchmark suite (`93,766` NIST JARVIS-DFT crystals and `2,069` Foundry-ML experimental band gaps) and generate paper figures:

```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/matgraphverify paper-eval \
  --epochs 16 \
  --batch-size 256 \
  --max-bench-clean 400 \
  --seeds 42 7 13
```

## Benchmark Summary

All splits group strictly by reduced chemical formula so no formula leaks across training (`74,746`), calibration (`9,557`), and test (`9,463`) sets. Full numbers live in [matphysbench_v1_report.md](https://github.com/bl3ck/matgraphverify/blob/main/reports/matphysbench_v1_report.md) and [paper/main.tex](https://github.com/bl3ck/matgraphverify/blob/main/paper/main.tex).

- **MatPhysBench v1 (`720` cases/seed across seeds `42, 7, 13`):** Reaches **`0.9827 +/- 0.0032` AUROC** and **`0.9030 +/- 0.0119` F1**, cutting missed errors (FAR) from `45.6%` (rules only) and `39.8%` (GNN only) down to **`10.7%`**.
- **Formula-only comparison (no 3D crystal files):** Reaches **`0.9664 +/- 0.0101` AUROC**, compared with `0.9551` for Composition Ridge + Rules and `0.9622` for CrabNet + Rules under the same rules and splits. With 3D crystal inputs, `CrystalPlausibilityGNN` achieves the lowest test MAE (`0.3122 eV` band gap vs. `0.6996 eV` Ridge and `0.3587 eV` CrabNet).
- **Closed-loop retry recovery:** Pass@1 to Pass@2 accuracy improves from **`33.3%` to `89.6%` (`+56.3 pp`)** with **`0.0%`** clean loss across `240` excerpts, and improves overall exact accuracy across **`154` claims from `22` arXiv papers (`MatPhysBench-Real`)** from **`70.1%` to `72.1%`** (`96.3%` clean preservation). Strict `alpha = 0.01` calibration cuts clean false alarms on `Real` from `36.1%` to **`14.8%`** (`2.0%` on `v1`).
- **Multi-vendor LLM judges (Google, OpenAI, Anthropic):** On `MatPhysBench v1` (seed 42), MatGraphVerify keeps the highest AUROC (**`0.9803`**) and row-swap recall (**`97.5%`** vs. `40.0%` to `87.5%`) while running **`225x` to `1,379x` faster** (`3.72 ms`) at `$0.00` API cost. On `MatPhysBench-Real`, it catches **`100%`** of formula OCR (`5/5`) and broken symbol (`4/4`) errors that most tested LLMs miss.
- **Hybrid filtering (`Det-Lock + LLM`):** Running MatGraphVerify locally before selective LLM routing lifts `MatPhysBench-Real` recall from `80.4%` to **`97.8%` (`0.9788` AUROC)** and cuts LLM API calls by **`20.1%` to `70.1%`**.

## Multi-Vendor LLM Evaluation CLI

Set `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` in a gitignored `.env` file (see [`.env.example`](https://github.com/bl3ck/matgraphverify/blob/main/.env.example)), then run:

```bash
# Multi-vendor LLM-as-judge comparison on MatPhysBench-Real
.venv/bin/matgraphverify llm-judge-multi \
  --input reports/matphysbench_real_claims.jsonl \
  --include-source-span \
  --output-json reports/llm_judge_multi_real.json

# Compare against single provider on MatPhysBench v1 or Real
make llm-judge-gemini
make llm-judge-real
```

## Multi-Turn Agent Environment & Socratic Pass@K Eval

Run multi-turn extraction evaluation (`MatPhysEnv`) with progressive Socratic diagnostics, leak-free verifier rewards, and SFT trajectory export:

```bash
# Controlled zero-overlap benchmark + Socratic repair JSONL export ($0 API cost)
make env-eval

# Evaluate against annotated MatPhysBench-Real claims or a live LLM judge
.venv/bin/matgraphverify env-eval \
  --source real \
  --input reports/matphysbench_real_claims.jsonl \
  --max-turns 3 \
  --hint-mode progressive
```

## Contributing and Security

See [CONTRIBUTING.md](https://github.com/bl3ck/matgraphverify/blob/main/CONTRIBUTING.md) before opening PRs. Report security issues via [SECURITY.md](https://github.com/bl3ck/matgraphverify/blob/main/SECURITY.md).
