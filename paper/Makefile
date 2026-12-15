.PHONY: test check check-protocols tables figures graphs \
        table-real fig-spf-emotions atlas contracted

PYTHON := python3
RESULTS := results
GENERATED := generated
RUN := PYTHONPATH=.:../src $(PYTHON) -m

test:
	PYTHONPATH=../src $(PYTHON) -m pytest ../tests --cov=msdpg -q

check-protocols:
	$(PYTHON) scripts/check_protocols.py

check: test check-protocols

# From the stored results: no model is fitted.
tables: table-real
	$(RUN) experiments.additional_analyses.tables

figures:
	$(RUN) experiments.make_figures
	$(RUN) experiments.additional_analyses.figures
	$(RUN) experiments.robustness.parity
	$(RUN) experiments.robustness.analyze --plot
	$(RUN) experiments.atlas.run --plot

# Fits one forest per graph and downloads the data; needs Graphviz.
graphs:
	$(RUN) experiments.plot_msdpg_graph
	$(RUN) experiments.flags_illustration

table-real:
	$(PYTHON) scripts/make_table_real.py --input $(RESULTS)/t4_real.csv --output $(GENERATED)/table_real.tex

fig-spf-emotions:
	$(PYTHON) scripts/make_atlas.py --input $(RESULTS)/atlas/atlas.json --dataset emotions --output $(GENERATED)/spf_emotions.png

atlas:
	$(PYTHON) scripts/make_atlas.py --input $(RESULTS)/atlas/atlas.json --output $(GENERATED)/atlas.png

contracted:
	@echo "Frozen contracted-view summary: $(RESULTS)/contracted_view/summary.json"
