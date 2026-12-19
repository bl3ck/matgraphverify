.PHONY: help test lint build serve paper-eval secret-env llm-judge-gemini docker-build docker-run deploy-cloudrun deploy-cloudbuild release clean

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PORT ?= 8765
HOST ?= 127.0.0.1
REGION ?= us-central1
SERVICE ?= matgraphverify
GCP_PROJECT ?= matgraphverify-app
IMAGE ?= ghcr.io/bl3ck/matgraphverify:latest

help:
	@echo "MatGraphVerify & MatPhysBench"
	@echo "============================="
	@echo "  make test              Run pytest test suite"
	@echo "  make lint              Run ruff lint checks"
	@echo "  make build             Build Python sdist and wheel into dist/"
	@echo "  make serve             Start local Verification Workbench (PORT=$(PORT))"
	@echo "  make paper-eval        Run full 3-seed NIST JARVIS-DFT + Foundry-ML suite"
	@echo "  make secret-env        Sync GEMINI_API_KEY from GCP Secret Manager to .env"
	@echo "  make llm-judge-gemini  Run Gemini LLM-as-judge vs MatGraphVerify on v1"
	@echo "  make docker-build      Build container image locally"
	@echo "  make docker-run        Run container locally on port 8080"
	@echo "  make deploy-cloudrun   Deploy container directly to Google Cloud Run"
	@echo "  make deploy-cloudbuild Submit build & deploy via cloudbuild.yaml"
	@echo "  make release VERSION=x.y.z  Tag and push vVERSION to trigger GoReleaser"
	@echo "  make clean             Remove build, test, and cache artifacts"

test:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m pytest -v

lint:
	$(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff) check src tests

build:
	$(PYTHON) -m build

serve:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli serve --host $(HOST) --port $(PORT) --checkpoint-dir artifacts/checkpoint --report-dir reports

paper-eval:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli paper-eval --epochs 16 --batch-size 256 --max-bench-clean 400 --seeds 42 7 13

secret-env:
	@umask 077 && printf 'GEMINI_API_KEY=' > .env && gcloud secrets versions access latest --secret=GEMINI_API_KEY --project=$(GCP_PROJECT) >> .env && printf '\n' >> .env && chmod 600 .env && echo "Synced GEMINI_API_KEY into .env (0600)"

llm-judge-gemini:
	MPLCONFIGDIR=/tmp/mpl $(PYTHON) -m matgraphverify.cli llm-judge-eval --input reports/matphysbench_v1.jsonl --provider gemini --model gemini-3.5-flash-lite --include-source-span --output-json reports/llm_judge_gemini_results.json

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

clean:
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
