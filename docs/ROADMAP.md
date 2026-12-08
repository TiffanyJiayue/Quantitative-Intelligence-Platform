# Development roadmap

This roadmap describes directions supported by the current architecture. It is not a promise of dates or release order.

## Release foundation

- Finalize the source-license and contribution policy.
- Rotate local service credentials and maintain public configuration templates only.
- Correct Python package discovery, template inclusion, and direct dependency declarations.
- Replace the development launcher with non-destructive process management.
- Establish reproducible environments, clean full-suite testing, and CI.
- Re-capture interface images from tagged releases and publish a concise changelog.

## Data preparation and provenance

- Implement the general variable-construction stage.
- Add immutable prepared-data snapshots and explicit rollback.
- Support branched preparation and research plans.
- Expand missing-data diagnostics and carefully scoped imputation methods.
- Add a complete prepared-data quality review alongside raw-data evidence.
- Improve machine-readable provenance for imports, transformations, and reports.

## Statistical coverage

- Build a dedicated time-series route, including model diagnostics and honest support boundaries.
- Extend non-panel robustness and evidence reporting.
- Add clearer discrete-outcome reporting beyond the current basic association path.
- Expand benchmark datasets and compare estimates with independent reference implementations.
- Seek external methodological review for diagnostics, thresholds, and report language.

## Prediction and causal analysis

- Strengthen prediction-time feature-availability contracts and leakage audits.
- Add durable prediction artifacts and calibration evidence where appropriate.
- Improve causal-design setup, assumption checklists, and design-specific reporting.
- Connect explicitly configured causal estimates to the combined report without silently selecting a causal strategy.

## Services and operations

- Remove process-global profile dependencies from concurrent service execution.
- Add asynchronous jobs, cancellation, durable result identifiers, and resource limits.
- Version API and MCP response schemas.
- Add deployment guidance, authentication boundaries, and structured audit logging.

## Documentation and accessibility

- Complete localization of engine-generated diagnostics.
- Maintain one current capability matrix instead of accumulating conflicting historical totals.
- Publish worked examples that show both successful analyses and cases where QIP refuses or limits a conclusion.
- Continue responsive, keyboard, contrast, and browser verification.
