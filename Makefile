# Entry points for the harness. Run from the repo root, with the venv active
# (or let this pick up ./.venv automatically).
#
#   make test          run tests/test_invariants.py
#   make tables        regenerate the generated tables from the result JSONs
#   make check-tables  check the nine hand-laid NAACL tables against the result JSONs
#
# Result JSONs are NOT regenerated here: rerunning the studies is slow and, for LoCoMo and
# the Gemini judge, needs data and API keys. See README.md ("Running each study").

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: test tables check-tables

test:
	$(PYTHON) -m unittest discover -s tests -v

# What this target does and does not regenerate:
#
#   * NAACL/submission/tables/tab_llm.tex  -- written by make_naacl_llm_table.py, reproduced
#     byte-for-byte from results/neurips/llm_answer_study.json and
#     results/naacl/llm_answer_study_qwen3.5_9b.json.
#   * NEURIPS/tab_*.tex  -- the one-column tables written by make_tables.py (git-ignored build
#     products). These are the source values for the paper's tables.
#
# The OTHER SEVEN NAACL tables (tab_matrix, tab_uninformative, tab_budget, tab_delay,
# tab_density, tab_marking, tab_squad) are LAID OUT BY HAND for the two-column ACL format:
# no script generates them, so this target does not touch them. Their numbers were copied
# from the NEURIPS/tab_*.tex versions; `make check-tables` verifies them against the JSONs.
tables:
	$(PYTHON) neurips_experiments/make_naacl_llm_table.py
	$(PYTHON) neurips_experiments/make_tables.py
	$(PYTHON) neurips_experiments/make_summary_table.py
	$(PYTHON) neurips_experiments/make_selector_table.py

# Parses every number in the nine hand-laid NAACL tables (and the numbers quoted in their
# captions) and checks each against the result JSONs at the printed precision. Read-only:
# it reports mismatches and exits non-zero, it never edits a table.
check-tables:
	$(PYTHON) neurips_experiments/check_naacl_tables.py
