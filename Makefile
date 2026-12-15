PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test demo features

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) -m amflm.train --demo --epochs 3

features:
	$(PYTHON) -m amflm.features
