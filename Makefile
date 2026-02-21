# ProbMC Framework Makefile
# Provides convenient commands for running, experimenting, and managing the framework

.PHONY: help run benchmark benchmark-accuracy paper clean clean-results install test test-cov format check lint download-data

# Default target
help:
	@echo "ProbMC Framework - Available Commands:"
	@echo ""
	@echo "Basic Usage:"
	@echo "  make run DATASET=path [OPERATION=fill|get-variance] [MODEL=path] [OUTPUT=path]"
	@echo "    - Fill missing values or get variance from a single file"
	@echo ""
	@echo "Benchmarking:"
	@echo "  make benchmark [TYPE=all|<benchmark_type>] [N_REPEATS=N] [OUT=dir]"
	@echo "    - TYPE=all: run all config-derived benchmark types"
	@echo "    - TYPE=<benchmark_type>: run one (e.g. missingness_mcar_movielens, uq_movielens)"
	@echo "    - Use N_REPEATS=1 for a quick smoke test"
	@echo "    - Run 'python -m probmc.cli benchmark --help' for the full list"
	@echo "  make benchmark-accuracy          - Run all accuracy benchmarks"
	@echo ""
	@echo "Paper Resources:"
	@echo "  make paper COMMAND=run [SUITES=accuracy,uq] [OUT=...]"
	@echo "  make paper COMMAND=postprocess MANIFEST=path [OUT=...]"
	@echo "  make paper COMMAND=tables AGGREGATED=path SUMMARY=path [OUT=...]"
	@echo ""
	@echo "Development:"
	@echo "  make install     				- Install package in development mode"
	@echo "  make test [TEST=configs|datasets|baselines|probmc|metrics] - Run tests (all or specific file)"
	@echo "  make test-cov    				- Run tests with coverage"
	@echo "  make format      				- Format code with black and isort"
	@echo "  make check       				- Check code formatting and style (black + isort + flake8)"
	@echo "  make lint        				- Alias for check"
	@echo ""
	@echo "Data Management:"
	@echo "  make download-data 			- Download all datasets (MovieLens)"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean       				- Clean temporary files and caches"
	@echo "  make clean-results			- Remove benchmark results (results/benchmarks)"
	@echo "  make help        				- Show this help message"

# Run ProbMC with a dataset file (fill or get-variance)
run:
	@if [ -z "$(DATASET)" ]; then \
		echo "Error: DATASET variable is required"; \
		echo "Usage: make run DATASET=path/to/data.csv [OPERATION=fill|get-variance] [MODEL=path] [OUTPUT=path]"; \
		exit 1; \
	fi
	@OPERATION=$${OPERATION:-fill}; \
	echo "Running ProbMC $$OPERATION with dataset: $(DATASET)"; \
	CMD="python -m probmc.cli $$OPERATION $(DATASET)"; \
	if [ -n "$(MODEL)" ]; then \
		CMD="$$CMD --model $(MODEL)"; \
	fi; \
	if [ -n "$(OUTPUT)" ]; then \
		CMD="$$CMD --output $(OUTPUT)"; \
	fi; \
	if [ -n "$(STRUCTURE)" ]; then \
		CMD="$$CMD --structure $(STRUCTURE)"; \
	fi; \
	if [ -n "$(RESIDUAL)" ]; then \
		CMD="$$CMD --residual $(RESIDUAL)"; \
	fi; \
	if [ -n "$(MASK)" ]; then \
		CMD="$$CMD --mask $(MASK)"; \
	fi; \
	eval $$CMD

# Install package in development mode (with research extras for baselines/benchmarks)
install:
	@echo "Installing ProbMC in development mode..."
	pip install -e ".[research]"

# Run tests (all or specific: make test TEST=configs)
test:
	@echo "Running tests..."
	@if [ -n "$(TEST)" ]; then \
		python -m pytest tests/test_$(TEST).py -v; \
	else \
		python -m pytest tests/ -v; \
	fi

# Run tests with coverage
test-cov:
	@echo "Running tests with coverage..."
	python -m pytest tests/ -v --cov=probmc --cov-report=term-missing

# Format code with black and isort
format:
	@echo "Formatting code with black and isort..."
	@python -m black probmc/ tests/
	@python -m isort probmc/ tests/
	@echo "✓ Code formatted successfully"

# Check code formatting and style
check:
	@echo "Checking code formatting and style..."
	@echo "  → Running black check..."
	@python -m black --check probmc/ tests/
	@echo "  → Running isort check..."
	@python -m isort --check-only probmc/ tests/
	@echo "  → Running flake8..."
	@python -m flake8 probmc/ tests/
	@echo "✓ All checks passed"

lint: check

# Run benchmarks (config-derived types; TYPE=all runs each)
benchmark:
	@TYPE=$${TYPE:-all}; \
	OUT=$${OUT:-results/benchmarks}; \
	if [ "$$TYPE" = "all" ]; then \
		echo "Running all benchmark types..."; \
		for btype in $$(python -c "from probmc.benchmarks.discovery import get_benchmark_types; print(' '.join(get_benchmark_types()))"); do \
			echo ""; \
			echo "Running $$btype..."; \
			python -m probmc.cli benchmark $$btype \
				$$([ -n "$(N_REPEATS)" ] && echo "--n-repeats $(N_REPEATS)") \
			--out $$OUT/$$btype; \
	done; \
	else \
		echo "Running $$TYPE benchmark..."; \
		python -m probmc.cli benchmark $$TYPE \
			$$([ -n "$(N_REPEATS)" ] && echo "--n-repeats $(N_REPEATS)") \
			--out $$OUT/$$TYPE; \
	fi

# Paper resource generation
paper:
	@if [ -z "$(COMMAND)" ]; then \
		echo "Error: COMMAND variable is required"; \
		echo "Usage: make paper COMMAND=run|postprocess|tables [ARGS...]"; \
		exit 1; \
	fi
	@if [ "$(COMMAND)" = "run" ]; then \
		SUITES=$${SUITES:-accuracy}; \
		OUT=$${OUT:-results/paper_run}; \
		python -m probmc.cli paper run --suites $$SUITES --out $$OUT \
			$$([ -n "$(OVERWRITE)" ] && echo "--overwrite") \
			$$([ -n "$(SAVE_RAW)" ] && echo "--save-raw"); \
	elif [ "$(COMMAND)" = "postprocess" ]; then \
		if [ -z "$(MANIFEST)" ]; then \
			echo "Error: MANIFEST variable is required for postprocess"; \
			exit 1; \
		fi; \
		OUT=$${OUT:-results/paper_run/summary}; \
		python -m probmc.cli paper postprocess --manifest $(MANIFEST) --out $$OUT \
			$$([ -n "$(METRICS)" ] && echo "--metrics $(METRICS)") \
			$$([ -n "$(BOOTSTRAP)" ] && echo "--bootstrap"); \
	elif [ "$(COMMAND)" = "tables" ]; then \
		if [ -z "$(AGGREGATED)" ] || [ -z "$(SUMMARY)" ]; then \
			echo "Error: AGGREGATED and SUMMARY variables are required for tables"; \
			exit 1; \
		fi; \
		OUT=$${OUT:-results/paper_run/tables}; \
		python -m probmc.cli paper tables \
			--aggregated $(AGGREGATED) \
			--summary $(SUMMARY) \
			--out $$OUT \
			$$([ -n "$(METRICS)" ] && echo "--metrics $(METRICS)") \
			$$([ -n "$(BUNDLE)" ] && echo "--bundle"); \
	else \
		echo "Error: Unknown COMMAND: $(COMMAND)"; \
		echo "Valid commands: run, postprocess, tables"; \
		exit 1; \
	fi

# Convenience: run all accuracy benchmarks
benchmark-accuracy:
	$(MAKE) benchmark TYPE=all

# Download datasets
download-data:
	@echo "Downloading datasets..."
	python -m probmc.cli data download

# Clean temporary files and caches
clean:
	@echo "Cleaning temporary files and caches..."
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name ".coverage" -delete 2>/dev/null || true
	@find . -type f -name "*.pkl" -delete 2>/dev/null || true
	@find . -type f -name "*.log" -delete 2>/dev/null || true
	@echo "Cleanup completed"

# Remove benchmark results
clean-results:
	@echo "Removing benchmark results..."
	@rm -rf results/benchmarks
	@echo "Done."
