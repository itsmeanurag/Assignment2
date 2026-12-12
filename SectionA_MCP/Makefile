PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
.PHONY: eval seed
eval:
	DATA_DB=data/demo.db DOCS_DIR=data/docs $(PYTHON) -m eval.score
seed:
	$(PYTHON) -m app.seed
