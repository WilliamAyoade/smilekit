# smilekit — data / fit / hedge / results
# Usage: make data && make fit && make hedge && make results
PY      ?= .venv/bin/python
CMAKE   ?= cmake
WORKERS ?= 0
export PYTHONPATH := $(CURDIR)

.PHONY: all venv core data fit hedge results test

all: results

venv:
	@test -x $(PY) || uv venv --python 3.13 .venv
	@$(PY) -c "import numpy, scipy, pandas, pyarrow, pybind11, pytest" 2>/dev/null \
		|| uv pip install --python $(PY) -r requirements.txt

core: venv
	$(CMAKE) -S cpp -B build \
		-DPython_EXECUTABLE="$(abspath $(PY))" \
		-Dpybind11_DIR="$$($(PY) -m pybind11 --cmakedir)"
	$(CMAKE) --build build -j

data: core
	@mkdir -p data/tardis data/history data/processed out
	@if [ ! -f data/history/trades_BTC.parquet ]; then \
		$(PY) scripts/fetch_history.py --start 2026-07-01 --end 2026-10-17; \
	fi
	@if [ ! -f data/history/dtb3.csv ]; then $(PY) scripts/fetch_fred.py; fi
	$(PY) scripts/fetch_tardis.py --months 24 --end 2026-10-01 --pause 20 --max-gb 7
	$(PY) scripts/build_data.py

fit: core
	$(PY) scripts/run_fit.py $(if $(filter-out 0,$(WORKERS)),--workers $(WORKERS),)

hedge: core
	$(PY) scripts/run_hedge.py

test: core
	$(PY) -m pytest -q
	./build/test_core

results: test
	$(PY) scripts/write_results.py
