# Representative implementation files

This directory contains selected, unmodified Python files from the inspected QIP development workspace. It is intended to make architectural and methodological claims inspectable without publishing the complete application source.

Included areas:

- `qip/core/`: model configuration, structured results, and the model registry;
- `qip/design.py`: research-design state and method recommendation logic;
- `qip/routes.py`: the explicit question-by-data-structure capability matrix;
- `qip/conclusion.py`: structured conclusion boundaries;
- `qip/regression/ols.py`: OLS implementation and covariance handling;
- `qip/panel/models.py`: pooled, FE, TWFE, and RE implementations;
- `qip/diagnostics/engine.py`: diagnostic orchestration;
- `qip/report/copilot.py`: the optional runtime-AI boundary;
- `tests/`: selected tests associated with the published design contracts.

This is not a dependency-complete package. Several imports point to files that are intentionally private or omitted. Do not use this directory as an installable QIP distribution.

The repository-level `NOTICE.md` applies to these files. No open-source license is granted.
