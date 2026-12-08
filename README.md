# QIP — Quantitative Intelligence Platform

QIP is an independent research-software project for structured quantitative analysis. It organizes data understanding, research design, statistical estimation, diagnostics, interpretation, and reporting as one traceable workflow.

This repository is a **curated development snapshot** prepared in December 2026. It documents the project and includes selected implementation files, interface captures, and a small licensed data example. It is **not a complete source distribution** and cannot be installed as the full QIP application.

No open-source license is granted in this snapshot. See [NOTICE.md](NOTICE.md).

## Research premise

QIP is built around a simple constraint: an analysis is not complete when a model returns a coefficient. The research question, sample construction, estimator, diagnostics, uncertainty, and claim boundary must remain visible together.

The project follows seven broad stages:

1. Understand the source data.
2. Prepare data through explicit, previewable decisions.
3. Define the research question and design.
4. Select and run an analysis appropriate to the data structure.
5. Diagnose reliability and compare specifications.
6. Interpret statistical, predictive, scenario, and causal results without conflating them.
7. Produce a report that preserves limitations and reproducibility metadata.

## Core principles

- Statistical values are produced by the computation engine, not by an AI model.
- Statistical association, fitted-change decomposition, predictive explanation, and causal attribution are kept separate.
- Unconfirmed research designs are limited to exploratory claims.
- Diagnostics are reported as individual green, yellow, or red findings rather than a composite score.
- Raw data, prepared data, research design, and model-effective samples are treated as distinct states.
- Runtime AI assistance is optional and disabled by default.

## Current capabilities

The full development workspace currently includes:

- recursive local-data discovery, schema inference, semantic profiles, data-quality inspection, and auditable preparation;
- descriptive analysis, trends, correlations, grouped rankings, outlier evidence, and structural-break exploration;
- research designs with outcomes, focal variables, controls, variable-specific lags, and sample windows;
- OLS, standardized regression, Ridge, Lasso, pooled panel models, FE, TWFE, RE, Hausman, and Mundlak/CRE;
- clustered and heteroskedasticity-robust inference, Driscoll–Kraay checks, panel diagnostics, specification matrices, and structured evidence cards;
- XGBoost with time-aware or entity-aware validation and SHAP-based predictive explanation;
- DID, event studies, regression adjustment, PSM, IPW, AIPW, and synthetic control;
- scenario analysis with uncertainty, support checks, and extrapolation warnings;
- Streamlit, CLI, FastAPI, and MCP interfaces backed by the same analysis engine;
- Chinese, English, and Spanish interface text, with some engine-generated diagnostic messages still in Chinese.

The precise support boundaries are documented in [Current status](docs/CURRENT_STATUS.md).

## Repository contents

```text
.
├── README.md
├── NOTICE.md
├── config.example.yaml
├── docs/                  Project architecture, methodology, status, and roadmap
├── assets/screenshots/    Selected interface captures from the development workspace
├── examples/              Licensed, compact data and an illustrative result summary
└── reference-code/        Selected real implementation files and tests
```

The `reference-code/` directory is provided to show concrete design and implementation decisions. Imports outside that directory are intentionally omitted; it must not be presented as a standalone package.

## Interface snapshots

Captured on 8 December 2026 using QIP’s built-in World Bank WDI panel of 50 economies from 2000 through 2025. The workspace uses a shared light blue-gray theme across its pages. The captures use the English interface, with some dataset and report labels still shown in Chinese.

The [research workflow](docs/RESEARCH_WORKFLOW.md) also shows the Exploration and Research Design pages.

### Home

![QIP home with the current WDI workspace and options for starting a study](assets/screenshots/home.jpg)

### Data overview

![QIP data overview](assets/screenshots/data-overview.jpg)

### Data preparation workbench

![QIP data preparation workbench](assets/screenshots/data-preparation.jpg)

### Association analysis

The specification comparison shows M0 and M1 together, with an estimate, confidence interval, and effective sample size for each model.

![QIP comparing reference and adjusted models for GDP growth](assets/screenshots/association-analysis.jpg)

### Report workspace

![QIP report preview showing the study variables, effective sample, estimator, and report downloads](assets/screenshots/report-workspace.jpg)

## Example material

[`examples/wdi-panel-demo/`](examples/wdi-panel-demo/) contains:

- a 30-row WDI subset covering five economies and 2018–2023;
- provenance and license information;
- a compact result summary produced by the full development workspace from the complete 50-economy demonstration dataset.

The compact sample illustrates data structure only. It is not claimed to reproduce the full-workspace result.

## Running and installation status

The complete private development workspace runs on Python 3.10+ and exposes Streamlit, CLI, FastAPI, and MCP entry points. Those complete application sources and deployment configuration are not included in this first public snapshot. Therefore:

- do not run `pip install .` from this repository;
- do not treat `reference-code/` as an installable package;
- use the documentation and example as a project record until a runnable distribution is explicitly released.

This boundary is intentional while source scope and licensing remain under review.

## Testing and validation

The development workspace contains unit, causal, counterfactual, integration, UI-contract, and audit tests. The latest preserved machine-readable verification evidence, dated 18 November 2026, records:

- 473 passing data-preparation, workspace, and related regression cases;
- 30 passing API, CLI, MCP, and report-pipeline integration cases;
- no failures, skips, or expected failures within those explicitly selected scopes.

These totals are not presented as full-suite coverage. A fresh clean full-suite run and CI workflow remain release-hardening tasks.

The December interface update was checked across all 11 workspace pages at desktop and narrow widths using the WDI demonstration data. See [Current status](docs/CURRENT_STATUS.md#december-interface-verification).

## AI-assisted development

QIP has been developed with AI-assisted coding, review, and documentation workflows. Product scope, research assumptions, statistical boundaries, and release decisions remain author-directed. AI-assisted changes are reviewed through code inspection, automated tests, and interface verification.

This development workflow is separate from QIP's optional runtime AI copilot. The runtime copilot may assist with field semantics and explanatory prose, but it does not estimate models or create statistical values. Generated prose containing numbers absent from the supplied statistical facts is rejected in favor of a rule-based fallback.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Research workflow](docs/RESEARCH_WORKFLOW.md)
- [Methodology](docs/METHODOLOGY.md)
- [Current status and limitations](docs/CURRENT_STATUS.md)
- [Data sources and attribution](docs/DATA_SOURCES.md)
- [Development roadmap](docs/ROADMAP.md)

## Project status

QIP is active research software. It is not a substitute for domain expertise, statistical review, or a defensible causal identification strategy. Current outputs should be read within the assumptions and boundaries documented alongside each analysis.
