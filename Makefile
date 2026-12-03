# Learned N-Body Surrogate — task runner.
#
# `make reproduce` is the reproducibility check: it runs the full Phase 1
# protocol twice and fails unless the two metrics files are byte-identical.
# That is only true because every RNG is seeded and torch's algorithms are
# pinned (see src/nbody_surrogate/training.py:set_seed).

PY      ?= python
SEED    ?= 0
EPOCHS  ?= 200
RESULTS := results
METRICS := $(RESULTS)/phase1_metrics.json

.DEFAULT_GOAL := help

.PHONY: help data train eval report test lint typecheck reproduce research clean

help:  ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

data:  ## Regenerate the milestone trajectory (MODIFIES a tracked file)
	@echo "Regenerating data/simulated/milestone_trajectory.npz"
	@echo "Note: cross-version numerics are not bit-identical (~3.5e-12 AU),"
	@echo "      so this will dirty the working tree. Commit only if intended."
	$(PY) -m nbody_surrogate.sim

# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

train:  ## Train the GNN and the MLP baseline under the Phase 1 protocol
	$(PY) train_gnn.py
	$(PY) train_baseline.py

eval:  ## One-step head-to-head on the held-out tail
	$(PY) evaluate_one_step.py

report:  ## Full Phase 1 protocol; writes $(METRICS)
	$(PY) phase1_report.py --epochs $(EPOCHS) --seed $(SEED) --out $(METRICS)

# ---------------------------------------------------------------------------
# Quality gates
# ---------------------------------------------------------------------------

test:  ## Run the test suite with the coverage gate
	$(PY) -m pytest -q --cov=src --cov-report=term-missing

lint:  ## Lint
	ruff check .

typecheck:  ## Type-check the package
	mypy src/nbody_surrogate

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

reproduce:  ## Run the protocol twice; fail unless the metrics are byte-identical
	@mkdir -p $(RESULTS)
	@echo "Run 1/2 ..."
	@$(PY) phase1_report.py --epochs $(EPOCHS) --seed $(SEED) \
		--out $(RESULTS)/run_a.json > $(RESULTS)/run_a.log 2>&1 \
		|| { echo "run 1 failed, see $(RESULTS)/run_a.log"; exit 1; }
	@echo "Run 2/2 ..."
	@$(PY) phase1_report.py --epochs $(EPOCHS) --seed $(SEED) \
		--out $(RESULTS)/run_b.json > $(RESULTS)/run_b.log 2>&1 \
		|| { echo "run 2 failed, see $(RESULTS)/run_b.log"; exit 1; }
	@if cmp -s $(RESULTS)/run_a.json $(RESULTS)/run_b.json; then \
		echo "reproduce: OK — two runs byte-identical"; \
		cp $(RESULTS)/run_a.json $(METRICS); \
		rm -f $(RESULTS)/run_b.json; \
	else \
		echo "reproduce: FAILED — runs differ:"; \
		diff $(RESULTS)/run_a.json $(RESULTS)/run_b.json | head -40; \
		exit 1; \
	fi

# ---------------------------------------------------------------------------
# The exploratory research scripts (formerly run_all_phases.sh)
# ---------------------------------------------------------------------------

research:  ## Run the Phase 8-12 research scripts (slow, exploratory)
	$(PY) train_gnn_residual.py
	$(PY) train_gnn_rollout.py
	$(PY) evaluate_stability.py
	$(PY) train_hnn.py
	$(PY) evaluate_energy_conservation.py
	$(PY) train_gnn_attention.py
	$(PY) analyze_attention_patterns.py
	$(PY) generate_varied_systems.py
	$(PY) evaluate_generalization.py
	$(PY) analyze_failure_modes.py

clean:  ## Remove transient result files
	rm -f $(RESULTS)/run_a.json $(RESULTS)/run_b.json $(RESULTS)/run_a.log $(RESULTS)/run_b.log
