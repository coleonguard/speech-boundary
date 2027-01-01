PYTHON ?= python3
CC ?= gcc
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: build check test score figures
build: lab/path.so

lab/path.so: lab/path.c
	$(CC) -std=c99 -O3 -shared -fPIC $< -o $@

check:
	cd lab && sha256sum --quiet -c CHECKSUMS.sha256
	$(PYTHON) lab/test_metrics.py
	$(PYTHON) lab/verify_choices.py

test: check build
	$(PYTHON) lab/offline.py lab/test_repair.py

score:
	REPORT="$(CURDIR)/build/rescored" $(PYTHON) lab/report.py --quick
	cmp lab/results/averages.csv build/rescored/averages.csv
	cmp lab/results/runs.csv build/rescored/runs.csv

figures:
	$(PYTHON) docs/figures.py

.PHONY: test-visualize
test-visualize:
	$(PYTHON) tools/test_visualize.py

.PHONY: test-worker
test-worker:
	$(PYTHON) tools/test_worker.py
	$(PYTHON) -m unittest lab.commercial.test_release tools.test_suppression
