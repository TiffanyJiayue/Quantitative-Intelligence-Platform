# Current status

Snapshot prepared: 8 December 2026.

## Implemented in the development workspace

- A Streamlit research workspace organized by data, design, analysis, and reporting stages, with a shared light theme across all 11 pages.
- A shared Python analysis engine used by Streamlit, CLI, FastAPI, and MCP interfaces.
- Dynamic local-data discovery and selected user-triggered remote imports.
- Rule-based semantic profiles with optional local embedding or compatible-LLM assistance.
- Auditable data preparation with combined preview, explicit confirmation, atomic application, history, and final confirmed-key validation.
- Descriptive, association, panel, prediction, causal, attribution, scenario, robustness, and reporting modules.
- Eighteen registered statistical or machine-learning models.
- Fifteen MCP tools backed by the shared service layer.
- Chinese, English, and Spanish UI localization.

## Partially supported

- Cross-sectional association supports basic models but not the full panel robustness matrix, evidence cards, or one-click report.
- Time-series association supports a limited baseline and HAC-oriented path but not a dedicated time-series model stack.
- Time-series prediction has rolling validation and lagged-feature support but no ARIMA, ETS, or VAR implementation.
- Cross-sectional scenarios require a previously fitted OLS result and do not have the full evidence-use framework.
- Some engine-generated diagnostics remain in Chinese even when the surrounding UI or report is localized.
- Preparation history stores recipes, hashes, and application events rather than immutable prepared-data snapshots.
- The quality stage focuses mainly on raw data; finalization revalidates confirmed keys but does not reproduce every raw-data quality view for the prepared frame.

## Not implemented

- A general variable-construction execution engine in the six-stage preparation workflow.
- Multiple or model-based missing-data imputation.
- Immutable prepared-data snapshots and one-click historical rollback.
- A multi-branch research/preparation plan library.
- A complete dedicated time-series econometrics stack.
- Time-series scenario analysis.
- Interrupted-time-series or structural-time-series causal analysis.
- Automatic causal estimation inside the one-click report and MCP analysis route.
- Asynchronous FastAPI analysis jobs and durable cross-process result storage.

## Preserved verification evidence

The latest machine-readable evidence retained in the development workspace is dated 18 November 2026:

| Scope | Result |
| --- | ---: |
| Data preparation, workspace integration, and related regression selection | 473 passed |
| FastAPI, CLI, MCP, and report-pipeline integration selection | 30 passed |
| Combined non-overlapping selected cases | 503 passed |

The records report no failures, skips, or expected failures in those scopes. They do not represent a fresh full-suite run, code-coverage percentage, or proof over every input and runtime environment.

The source workspace currently contains 84 test modules and 756 test-function definitions before parameter expansion. Existing historical documents contain older, conflicting totals and should not be used as current release claims.

## December interface verification

On 8 December 2026, the interface update passed 285 selected tests covering the workspace, presentation, and related analysis behavior. The WDI walkthrough checked all 11 pages at 1366 × 850 and 390 × 844. The M0 and M1 comparison displayed the same estimates and model-specific effective sample sizes at both widths. See the [interface captures](../README.md#interface-snapshots).

## Public-snapshot boundary

This repository omits:

- the complete application source;
- local credentials and configuration;
- research profiles and saved designs;
- private, incoming, or unverified datasets;
- local model weights;
- virtual environments, caches, backups, logs, and bulk outputs;
- original Git history and internal development instructions.

The selected files under `reference-code/` are exact implementation files from the inspected workspace, but their dependency closure is deliberately incomplete.

## Release-hardening findings

Before a future runnable source release, the development project needs:

- corrected package discovery for all `qip` subpackages and report templates;
- an explicit decision on whether the Streamlit application is packaged or run from source;
- direct dependency declarations for imported libraries such as PyYAML and requests;
- separation of optional embedding dependencies;
- a safe public launcher that does not terminate unrelated processes occupying configured ports;
- a clean full-suite run in an isolated environment and an automated CI workflow;
- a final source-license decision.
