.DEFAULT_GOAL := help

.PHONY: help setup install check fmt format format-check test lint build serve \
	paper-eval real-bench-eval env-eval secret-env llm-judge-gemini llm-judge-real \
	paper arxiv paper-clean docker-build docker-run deploy-cloudrun deploy-cloudbuild release clean

VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
RUFF ?= $(if $(wildcard $(VENV)/bin/ruff),$(VENV)/bin/ruff,ruff)
PORT ?= 8765
HOST ?= 127.0.0.1
REGION ?= us-central1
SERVICE ?= matgraphverify
GCP_PROJECT ?= matgraphverify-app
IMAGE ?= ghcr.io/bl3ck/matgraphverify:latest

help:
	@echo "MatGraphVerify & MatPhysBench"
	@echo "============================="
	@echo "Dev & Quality:"
	@echo "  make setup             Create $(VENV) and install editable package + dev deps"
	@echo "  make check             Run lint + format-check + pytest test suite"
	@echo "  make test              Run pytest test suite"
	@echo "  make lint              Run ruff lint checks"
	@echo "  make fmt               Format src, tests, and scripts with ruff"
	@echo "  make format-check      Check formatting without modifying files"
	@echo "  make build             Build Python sdist and wheel into dist/"
	@echo ""
	@echo "App & Benchmarks:"
	@echo "  make serve             Start local Verification Workbench (PORT=$(PORT))"
	@echo "  make paper-eval        Run full 3-seed NIST JARVIS-DFT + Foundry-ML suite"
	@echo "  make real-bench-eval   Score MatPhysBench-Real claims JSONL"
	@echo "  make env-eval          Run multi-turn Socratic verifier env benchmark"
	@echo "  make secret-env        Sync GEMINI_API_KEY from GCP Secret Manager to .env"
	@echo "  make llm-judge-gemini  Run Gemini LLM-as-judge vs MatGraphVerify on v1"
	@echo "  make llm-judge-real    Run Gemini LLM-as-judge vs MatGraphVerify on Real"
	@echo ""
	@echo "Manuscript & Release:"
	@echo "  make paper             Compile paper/main.pdf via pdflatex + bibtex"
	@echo "  make arxiv             Build and isolate-test artifacts/matgraphverify_arxiv_submission.tar.gz"
	@echo "  make paper-clean       Remove auxiliary LaTeX build files"
	@echo "  make release VERSION=x.y.z  Tag and push vVERSION to trigger GoReleaser"
	@echo ""
	@echo "Container & Cloud Run:"
	@echo "  make docker-build      Build container image locally"
	@echo "  make docker-run        Run container locally on port 8080"
	@echo "  make deploy-cloudrun   Deploy container directly to Google Cloud Run"
	@echo "  make deploy-cloudbuild Submit build & deploy via cloudbuild.yaml"
	@echo "  make clean             Remove build, test, and LaTeX temp artifacts"

setup: install

install:
	@test -d $(VENV) || python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -e ".[dev]"

check: lint format-check test

test:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m pytest -v

lint:
	$(RUFF) check src tests scripts

fmt: format

format:
	$(RUFF) format src tests scripts

format-check:
	$(RUFF) format --check src tests scripts

build:
	$(PYTHON) -m build

serve:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli serve --host $(HOST) --port $(PORT) --checkpoint-dir artifacts/checkpoint --report-dir reports

paper-eval:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli paper-eval --epochs 16 --batch-size 256 --max-bench-clean 400 --seeds 42 7 13

real-bench-eval:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli real-bench-eval --claims-jsonl reports/matphysbench_real_claims.jsonl --output-json reports/matphysbench_real_results.json

env-eval:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli env-eval --source controlled --output-json reports/env_eval_results.json --export-socratic-jsonl reports/socratic_pass2.jsonl

secret-env:
	@umask 077 && printf 'GEMINI_API_KEY=' > .env && gcloud secrets versions access latest --secret=GEMINI_API_KEY --project=$(GCP_PROJECT) >> .env && printf '\n' >> .env && chmod 600 .env && echo "Synced GEMINI_API_KEY into .env (0600)"

llm-judge-gemini:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli llm-judge-eval --input reports/matphysbench_v1.jsonl --provider gemini --model gemini-3.5-flash-lite --include-source-span --output-json reports/llm_judge_gemini_results.json

llm-judge-real:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli llm-judge-eval --input reports/matphysbench_real_claims.jsonl --provider gemini --model gemini-3.5-flash-lite --include-source-span --output-json reports/llm_judge_real_results.json

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex > /dev/null && bibtex main > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null && pdflatex -interaction=nonstopmode main.tex > /dev/null
	@rm -f paper/main.aux paper/main.blg paper/main.log paper/main.out
	@echo "Built paper/main.pdf"

arxiv: paper
	cd paper && tar -czf ../artifacts/matgraphverify_arxiv_submission.tar.gz main.tex main.bbl figures/fig1_ablation_and_modality.pdf figures/fig2_conformal_coverage.pdf figures/fig3_closed_loop_recovery.pdf figures/fig4_real_and_llm_judge.pdf
	@rm -rf /tmp/mgv_arxiv_check && mkdir -p /tmp/mgv_arxiv_check && tar -xzf artifacts/matgraphverify_arxiv_submission.tar.gz -C /tmp/mgv_arxiv_check
	@pdflatex -interaction=nonstopmode -output-directory=/tmp/mgv_arxiv_check /tmp/mgv_arxiv_check/main.tex > /dev/null
	@pdflatex -interaction=nonstopmode -output-directory=/tmp/mgv_arxiv_check /tmp/mgv_arxiv_check/main.tex > /tmp/mgv_arxiv_check/check.log
	@grep -E "Output written|Warning|Undefined" /tmp/mgv_arxiv_check/check.log
	@rm -rf /tmp/mgv_arxiv_check

paper-clean:
	rm -f paper/*.aux paper/*.blg paper/*.log paper/*.out

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 8080:8080 -e PORT=8080 $(IMAGE)

deploy-cloudrun:
	gcloud run deploy $(SERVICE) --source . --region $(REGION) --allow-unauthenticated --port=8080 --memory=2Gi --cpu=2 --timeout=300 --concurrency=20 --set-env-vars=PYTHONUNBUFFERED=1,MPLCONFIGDIR=/tmp/mpl

deploy-cloudbuild:
	gcloud builds submit --config cloudbuild.yaml .

release:
	@test -n "$(VERSION)" || (echo "Usage: make release VERSION=0.1.1" && exit 1)
	git tag -a "v$(VERSION)" -m "release: v$(VERSION)"
	git push origin main "v$(VERSION)"

clean: paper-clean
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
