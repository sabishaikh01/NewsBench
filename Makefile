UV ?= uv
DEVICE ?= cpu
MODEL ?= all
PROFILE ?= full
FLAGS ?=
RUN = $(UV) run --frozen --extra $(DEVICE)
CLI = $(RUN) python -m src.cli
SMALL = $(if $(filter smoke,$(PROFILE)),--smoke,)

.PHONY: setup prepare data train resume tune evaluate eval explain export serve monitor smoke pipeline verify test lint format check notebooks report
setup:
	$(UV) sync --frozen --extra $(DEVICE)

prepare tune evaluate explain export serve monitor pipeline verify:
	$(CLI) $@ $(SMALL) $(FLAGS)

eval: evaluate

data:
	$(RUN) python -m dvc repro prepare

train:
	$(CLI) train --model $(MODEL) $(SMALL) $(FLAGS)

resume:
	$(CLI) train --model $(MODEL) --resume $(SMALL) $(FLAGS)

smoke:
	$(CLI) smoke $(FLAGS)

test:
	$(RUN) python -m pytest

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts
	$(RUN) python -m mypy src tests scripts

check: test lint

format:
	$(RUN) ruff check src tests scripts --fix
	$(RUN) ruff format src tests scripts

notebooks:
	$(RUN) python scripts/notebooks.py $(PROFILE)

report:
	$(RUN) python scripts/report.py $(PROFILE)
