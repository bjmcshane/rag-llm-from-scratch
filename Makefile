.DEFAULT_GOAL := help
.PHONY: help check-uv check-pkg venv install sync-frozen \
	add add-dev remove remove-dev lock lock-check upgrade upgrade-pkg outdated tree \
	one-doc tokenizer shards train train-resume train-trial generate generate-trial chat \
	eval eval-trial ask eval-rag \
	lint format test test-rust clean

UV ?= uv
PY := .venv/bin/python
VENV_PROMPT := rag-agent

# Modules under src/ run with `-m` from src/ (see src/README.md).
RUN := $(UV) run --directory src python -m
CKPT_DIR := $(CURDIR)/data/checkpoints/bpe_4096
TRIAL_DIR := $(CURDIR)/data/checkpoints/trial

# Override on the command line, e.g. `make generate PROMPT="Once upon a time"`.
# ARGS is passed straight through to the script: `make train-trial ARGS="--n-layer 6"`.
N_DOCS ?= 500
VOCAB ?= 4096
PROMPT ?= The history of
QUESTION ?=
ARGS ?=
export PROMPT QUESTION  # recipes read them as $$PROMPT / $$QUESTION, so quotes can't break the command

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@ / {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
		/^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check-uv:
	@command -v $(UV) >/dev/null 2>&1 || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

check-pkg:
	@test -n "$(PKG)" || { echo "PKG is required, e.g. PKG=httpx"; exit 1; }

##@ Environment

venv: check-uv ## Create .venv (prompt: rag-agent) with the pinned Python (.python-version)
	$(UV) venv --allow-existing --prompt $(VENV_PROMPT)

install: venv ## Sync .venv to uv.lock (runtime + dev)
	$(UV) sync

sync-frozen: venv ## Install exactly what uv.lock says; fail if it is stale (CI)
	$(UV) sync --locked

##@ Dependencies (pyproject.toml + uv.lock)

add: check-uv check-pkg ## Add a runtime dependency: make add PKG=httpx
	$(UV) add "$(PKG)"

add-dev: check-uv check-pkg ## Add a dev dependency: make add-dev PKG=mypy
	$(UV) add --dev "$(PKG)"

remove: check-uv check-pkg ## Remove a runtime dependency: make remove PKG=httpx
	$(UV) remove "$(PKG)"

remove-dev: check-uv check-pkg ## Remove a dev dependency: make remove-dev PKG=mypy
	$(UV) remove --dev "$(PKG)"

lock: check-uv ## Update uv.lock after editing pyproject.toml by hand
	$(UV) lock

lock-check: check-uv ## Check that uv.lock matches pyproject.toml (changes nothing)
	$(UV) lock --check

upgrade: check-uv ## Re-resolve uv.lock to the newest allowed versions (then: make install)
	$(UV) lock --upgrade

upgrade-pkg: check-uv check-pkg ## Upgrade one package in uv.lock: make upgrade-pkg PKG=torch (then: make install)
	$(UV) lock --upgrade-package "$(PKG)"

outdated: check-uv ## List direct dependencies, marking those with a newer release
	$(UV) tree --outdated --depth 1

tree: check-uv ## Show the full dependency tree
	$(UV) tree

##@ Data

one-doc: ## Fetch, clean and tokenize one Common Crawl doc (downloads)
	$(UV) run python src/one_doc.py

tokenizer: ## Train the BPE tokenizer; downloads docs if not cached (N_DOCS=500 VOCAB=4096)
	$(RUN) tokenizer.train_bpe --n-docs $(N_DOCS) --vocab-size $(VOCAB) $(ARGS)

shards: ## Tokenize the docs into training shards (rerun after `make tokenizer`)
	$(RUN) tokenizer.pack_shards --tokenizer "$(CURDIR)/data/tokenizer/bpe_$(VOCAB).json" $(ARGS)

##@ Training

train-trial: ## Quick 200-step run into data/checkpoints/trial (safe to repeat)
	$(RUN) training.train --max-steps 200 --eval-every 100 --out-dir "$(TRIAL_DIR)" $(ARGS)

train: ## Full run from scratch; FORCE=1 to overwrite an existing checkpoint
	@test -n "$(FORCE)" || test ! -e "$(CKPT_DIR)/last.pt" || { \
		echo "$(CKPT_DIR) already has a checkpoint, and this would overwrite it."; \
		echo "Continue it with 'make train-resume STEPS=6000', or start over with 'make train FORCE=1'."; \
		exit 1; }
	$(RUN) training.train --out-dir "$(CKPT_DIR)" $(ARGS)

train-resume: ## Continue from last.pt up to STEPS total steps: make train-resume STEPS=6000
	@test -n "$(STEPS)" || { echo "STEPS (the new total) is required, e.g. STEPS=6000"; exit 1; }
	$(RUN) training.train --resume --max-steps $(STEPS) --out-dir "$(CKPT_DIR)" $(ARGS)

##@ Text generation

generate: ## Generate from best.pt: make generate PROMPT="Once upon a time"
	$(RUN) inference.generate --checkpoint "$(CKPT_DIR)/best.pt" --prompt "$$PROMPT" $(ARGS)

generate-trial: ## Same, from the `make train-trial` model
	$(RUN) inference.generate --checkpoint "$(TRIAL_DIR)/best.pt" --prompt "$$PROMPT" $(ARGS)

chat: ## Type prompts one at a time (Ctrl-D quits)
	$(RUN) inference.generate --checkpoint "$(CKPT_DIR)/best.pt" $(ARGS)

##@ Evaluation

eval: ## Perplexity on the val split + fixed samples, saved as eval_best.json (BASELINE=old.json to compare)
	$(RUN) utils.evaluate --checkpoint "$(CKPT_DIR)/best.pt" $(if $(BASELINE),--baseline "$(abspath $(BASELINE))") $(ARGS)

eval-trial: ## Same, for the `make train-trial` model
	$(RUN) utils.evaluate --checkpoint "$(TRIAL_DIR)/best.pt" $(if $(BASELINE),--baseline "$(abspath $(BASELINE))") $(ARGS)

##@ Retrieval (recruiter Q&A over corpus/)

ask: ## Top passages for a question: make ask QUESTION="Are you open to remote work?"
	@test -n "$$QUESTION" || { echo 'QUESTION is required, e.g. QUESTION="What have you built with RAG?"'; exit 1; }
	$(RUN) rag.ask "$$QUESTION" $(ARGS)

eval-rag: ## Retrieval recall/MRR on corpus/eval.yaml, saved to data/rag/ (BASELINE=old.json to compare)
	$(RUN) rag.evaluate $(if $(BASELINE),--baseline "$(abspath $(BASELINE))") $(ARGS)

##@ Code quality

lint: ## Lint with ruff
	$(UV) run ruff check src

format: ## Format with ruff
	$(UV) run ruff format src
	$(UV) run ruff check --fix src

test: ## Run pytest
	$(UV) run pytest

test-rust: ## Run Rust unit tests (rust/dedup)
	cd rust/dedup && PYO3_PYTHON=$(CURDIR)/$(PY) cargo test

clean: ## Remove .venv and caches (keeps uv.lock)
	rm -rf .venv .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
