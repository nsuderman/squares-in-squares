.PHONY: help install build-rust build-evand test test-py test-rust verify build-sub check-secrets sync-git

PYTHON ?= .venv/bin/python
CARGO ?= cargo

help: ## Show available make targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install Python package in editable mode with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

build-rust: ## Build the primary Rust solver suite (release)
	$(CARGO) build --release --manifest-path rust/Cargo.toml

build-evand: ## Build third-party fq, anneal, and harden Rust binaries (release)
	$(CARGO) build --release --manifest-path third_party/evand_packer/Cargo.toml

test: test-py test-rust ## Run both Python and Rust test suites

test-py: ## Run Python unit and hygiene tests
	$(PYTHON) -m pytest -v

test-rust: ## Run Rust solver unit tests
	$(CARGO) test --manifest-path rust/Cargo.toml

verify: ## Verify all 1,000 packings in submissions/latest.csv with parallel official metric
	$(PYTHON) scripts/verify_store.py --csv submissions/latest.csv --workers 24

build-sub: ## Export solutions/best/ to submissions/latest.csv
	$(PYTHON) scripts/build_submission.py

check-secrets: ## Scan repository for leaked secrets, IPs, personal paths, or binaries
	$(PYTHON) scripts/check_secrets.py

sync-git: ## Run secret check + tests, commit any changes, and push to GitHub
	$(PYTHON) scripts/sync_github.py
