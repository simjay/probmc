# ProbMC Framework Makefile
# Provides convenient commands for running, experimenting, and managing the framework

.PHONY: help run clean install test format check download-data benchmark-poc benchmark-canonical benchmark-ablation benchmark-missingness paper-benchmark install-industrial-deps docs docs-strict view-docs

# Default target
help:
	@echo "ProbMC Framework - Available Commands:"
	@echo ""
	@echo "Basic Usage:"
	@echo "  make run DATASET=path/to/data.csv [MODEL=path/to/model.pkl]"
	@echo ""
	@echo "Development:"
	@echo "  make install     				- Install package in development mode"
	@echo "  make test        				- Run unit tests"
	@echo "  make format      				- Format code with black and isort"
	@echo "  make check       				- Check code formatting and style (black + isort + flake8)"
	@echo "  make lint        				- Alias for check"
	@echo ""
	@echo "Benchmarking:"
	@echo "  make benchmark-poc         	- Quick POC run (minimal, ~1 min) to verify pipeline"
	@echo "  make benchmark-canonical    	- Full baseline comparison (~10 min, includes implicit ALS for large datasets)"
	@echo "  make benchmark-ablation     	- Component ablation study"
	@echo "  make benchmark-missingness 	- Missingness pattern comparison"
	@echo "  make paper-benchmark       	- Run full paper pipeline (all suites + post-processing)"
	@echo "  make install-industrial-deps	- Install optional implicit dependencies"
	@echo ""
	@echo "Data Management:"
	@echo "  make download-data 			- Download all datasets (MovieLens + Netflix)"
	@echo ""
	@echo "Documentation:"
	@echo "  make docs        				- Build documentation with Sphinx"
	@echo "  make view-docs   				- Build and serve documentation locally"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean       				- Clean temporary files and caches"
	@echo "  make help        				- Show this help message"
	@echo ""
	@echo "For custom benchmarks, see docs/benchmarking_guide.md"

# Run ProbMC with a dataset file
run:
	@if [ -z "$(DATASET)" ]; then \
		echo "Error: DATASET variable is required"; \
		echo "Usage: make run DATASET=path/to/data.csv [MODEL=path/to/model.pkl]"; \
		exit 1; \
	fi
	@echo "Running ProbMC with dataset: $(DATASET)"
	@if [ -n "$(MODEL)" ]; then \
		echo "Model will be saved to: $(MODEL)"; \
		python -m probmc -d "$(DATASET)" -m "$(MODEL)"; \
	else \
		python -m probmc -d "$(DATASET)"; \
	fi

# Install package in development mode
install:
	@echo "Installing ProbMC in development mode..."
	pip install -e .

# Run unit tests
test:
	@echo "Running unit tests..."
	python -m pytest tests/ -v --cov=probmc --cov-report=term-missing

# Run end-to-end tests only
e2e:
	@echo "Running end-to-end tests..."
	python -m pytest tests/e2e/test_pipeline.py -v

# Format code with black and isort
format:
	@echo "Formatting code with black and isort..."
	@python -m black probmc/ tests/ || python -m black probmc/ tests/
	@python -m isort probmc/ tests/ || python -m isort probmc/ tests/
	@echo "✓ Code formatted successfully"

# Check code formatting and style
check:
	@echo "Checking code formatting and style..."
	@echo "  → Running black check..."
	@python -m black --check probmc/ tests/ || python -m black --check probmc/ tests/
	@echo "  → Running isort check..."
	@python -m isort --check-only probmc/ tests/ || python -m isort --check-only probmc/ tests/
	@echo "  → Running flake8..."
	@python -m flake8 probmc/ tests/ || python -m flake8 probmc/ tests/
	@echo "✓ All checks passed"
	
# Quick POC benchmark (fast, minimal run to verify pipeline)
benchmark-poc:
	@echo "Running POC benchmark (minimal canonical, 1 repeat)..."
	@python scripts/run_poc_benchmark.py

# Run canonical benchmark
benchmark-canonical:
	@echo "Running canonical benchmark suite on MovieLens 100K (ProbMC: linear regression + ALS)..."
	@python -m probmc.cli benchmark canonical --out results/benchmarks

# Run ablation benchmark
benchmark-ablation:
	@echo "Running ablation benchmark (component analysis) on MovieLens 1M..."
	@python -m probmc.cli benchmark ablation --out results/benchmarks

# Run missingness pattern benchmark
benchmark-missingness:
	@echo "Running missingness pattern benchmark (MCAR, MAR, MNAR) on synthetic data..."
	@python -m probmc.cli benchmark missingness --out results/benchmarks

# Run full paper benchmark pipeline
paper-benchmark:
	@echo "Running full paper benchmark pipeline..."
	@python -m probmc.cli paper run --suites canonical --out results/paper_run --overwrite
	@echo "Aggregating results..."
	@python -m probmc.cli paper postprocess --manifest `ls -dt results/paper_run/run_* | head -1`/paper_benchmark_manifest.json --out results/paper_run/summary --plot
	@echo "Generating LaTeX tables..."
	@python -m probmc.cli paper tables --aggregated results/paper_run/summary/aggregated_comparisons.csv --summary results/paper_run/summary/probmc_vs_best.csv --out results/paper_run/tables
	@echo "✓ Paper benchmark pipeline complete"

# Download datasets
download-data:
	@echo "Installing data download dependencies..."
	pip install -e ".[data]"
	@echo "Downloading datasets..."
	python -m probmc.cli data download

# Build documentation
docs:
	@echo "Building documentation..."
	@cd docs && $(MAKE) html
	@echo "✓ Documentation built successfully"
	@echo "  → Open docs/_build/html/index.html to view"

# Build documentation in strict mode (warnings as errors)
docs-strict:
	@echo "Building documentation (strict)..."
	@python -m sphinx -W -b html docs docs/_build/html
	@echo "✓ Documentation built successfully (strict)"

# Build and serve documentation
view-docs: docs
	@echo "Starting documentation server..."
	@echo "  → Documentation available at: http://localhost:8000"
	@echo "  → Press Ctrl+C to stop the server"
	@cd docs/_build/html && python -m http.server 8000

# Clean temporary files and caches
clean:
	@echo "Cleaning temporary files and caches..."
	@find . -type f -name "*.pyc" -delete
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".coverage" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pkl" -delete 2>/dev/null || true
	@find . -type f -name "*.log" -delete 2>/dev/null || true
	@echo "Cleanup completed"

install-industrial-deps:
	@echo "Installing industrial baseline dependencies (implicit)..."
	pip install -e ".[baselines-industrial]"
