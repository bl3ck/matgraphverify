# Contributing to MatGraphVerify

Thank you for contributing to **MatGraphVerify & MatPhysBench**. We welcome bug reports, benchmark evaluations, documentation improvements, and well-scoped code contributions.

## Before Writing Code: Discuss First

Direct pushes to `main` are disabled for everyone, and every Pull Request must pass CI before merging.

1. **Questions & Benchmark Discussions:** Start a thread in [GitHub Discussions](https://github.com/bl3ck/matgraphverify/discussions).
2. **Bug Reports:** Open an issue using the **Bug Report** template (`bug`, `needs-triage`) with a minimal reproducible Python/CLI snippet.
3. **New Features, Model Architecture, or Benchmark Changes:** Open an issue using the **Feature / Benchmark Proposal** template (`enhancement`, `needs-triage`) first. Wait for maintainer triage and design agreement (`ready-for-pr`) before writing a PR.
4. **When You Can Open a PR Directly:** Small typo/documentation fixes, test additions, or issues already tagged `ready-for-pr`, `good first issue`, or `help wanted`.

## Benchmark & Evaluation Integrity Rules

- **Zero Formula Leakage:** Any dataset split changes for `MatPhysBench` must strictly preserve zero `reduced_formula` overlap between training, calibration, and test splits.
- **No Unapproved Metric Changes:** Do not alter conformal calibration, ground-truth labels, or benchmark definitions without documenting the change on the proposal issue.
- **Deterministic Offline Tests:** Keep unit tests fast and runnable offline without live Gemini or OpenAI API keys.

## Development Workflow

1. Fork [bl3ck/matgraphverify](https://github.com/bl3ck/matgraphverify) and branch off `main`.
2. Set up the local environment:

   ```bash
   make setup
   source .venv/bin/activate
   ```

3. Run local quality and unit checks (matches GitHub CI):

   ```bash
   make check
   ```

   This runs `ruff check src tests`, `ruff format --check src tests`, and `pytest -v`.
4. Reference the related issue using `Fixes #<number>` or `Towards #<number>`.

## AI-Assisted Contributions

If you use AI tools when drafting code, tests, or documentation:

- Personally inspect, understand, and run every change you submit.
- Do not submit unreviewed bulk refactors or boilerplate AI summaries.
- Disclose AI assistance honestly in the PR template.

## Security Issues

Do **not** report security vulnerabilities (such as file upload/parsing issues in the workbench or unsafe deserialization) in public issues or discussions. Follow [SECURITY.md](SECURITY.md).

## Licensing

By submitting a pull request to MatGraphVerify, you agree that your contributions are licensed under the project's [MIT License](LICENSE).
