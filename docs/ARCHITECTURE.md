# Architecture

## Overview

QIP separates data state, research decisions, statistical computation, interpretation, and delivery interfaces. The separation is intended to prevent interface or language-generation layers from silently changing statistical facts.

```mermaid
flowchart TD
    A[Local files, packages, or user-triggered remote import] --> B[Data loading and source snapshot]
    B --> C[Schema, quality, and semantic profile]
    C --> D[Auditable preparation plan]
    D --> E[Prepared analysis frame]
    C --> F[Research question and ResearchDesign]
    E --> G[Route and method recommendation]
    F --> G
    G --> H[Model registry and statistical engines]
    H --> I[Diagnostics and robustness]
    H --> J[Attribution and scenarios]
    I --> K[Evidence cards and conclusion boundary]
    J --> K
    K --> L[Rule-based narrative and report builder]
    L --> M[Streamlit, CLI, FastAPI, and MCP]
    N[Optional AI copilot] --> L
    H -. statistical facts only .-> N
```

## Major layers

### Data and state

The data layer loads CSV, Excel, Parquet, JSON, selected offline package datasets, and user-triggered remote sources. It computes content hashes, infers structure, builds data-quality evidence, and maintains a distinction between raw and prepared data.

Preparation is expressed as a plan. A plan is previewed as a combined transformation before explicit confirmation and application. Confirmed unique keys are revalidated against the final prepared result. The current history stores recipes, hashes, and application records; it is not an immutable data-snapshot store.

### Semantic profile and research design

`DatasetProfile` describes candidate field roles, labels, units, and meanings. Rule-based inference is primary; optional local embeddings or an explicitly enabled compatible LLM can supplement field matching.

`ResearchDesign` records the question type, outcome, focal variables, controls, variable-specific lags, sample period, rationale, exclusions, entity and time fields, and confirmation state. A design without confirmed focal variables is capped at exploratory wording.

### Routing and recommendation

The route registry maps each combination of research question and data structure to one of three states: supported, partially supported, or unsupported. It supplies a closest available alternative when a route is not implemented. This prevents a general-purpose interface from implying that every method is valid for every dataset.

### Statistical computation

The central model registry exposes a common `ModelConfig -> ModelResult` contract. Statistical modules write estimates, uncertainty, fit metrics, diagnostics, artifacts, warnings, data versions, random seeds, sample indices, and library versions into structured results.

Association, panel, prediction, causal, attribution, scenario, and robustness modules use this contract or a closely related structured workflow. Report code reads these outputs instead of recomputing model values.

### Evidence and interpretation

Diagnostics are not collapsed into a single score. The evidence layer compares baseline inference, alternative estimators, sample sensitivity, differenced forms, trends, time stability, and coefficient-specific risks. Structured conclusion cards state what was found, how reliable it appears, what may be said, what may not be said, and what should happen next.

### Interfaces

- Streamlit provides the interactive research workspace.
- The CLI exposes model listing, demo analysis, UI, API, and MCP commands.
- FastAPI exposes direct model and service endpoints.
- MCP exposes the shared service layer to agentic or external workflows.

The service layer serializes operations that depend on process-global profile state. Long analyses are synchronous in the current FastAPI implementation, while MCP can report progress.

## Runtime AI boundary

The optional runtime copilot can help with field semantics and prose. It does not estimate models. Before accepting generated prose, QIP checks that numeric tokens in the response already exist in the supplied statistical facts; otherwise it falls back to deterministic text.

This check reduces one class of numerical invention but is not a general factual-verification system. Statistical and causal validity continues to depend on the engine, data, design, diagnostics, and researcher review.

## Persistence and reproducibility

Model metadata records data hashes, random seeds, configuration, sample information, and library versions. Local profiles and preparation plans are stored outside the source tree in the private development workspace. Model-result caches used by the service layer are in memory and are lost on restart.
