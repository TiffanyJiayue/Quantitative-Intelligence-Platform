# Research workflow

QIP is organized around a research sequence rather than around a catalogue of algorithms.

## 1. Understand the data

The first stage separates source facts from research choices. QIP inspects data shape, field storage, candidate entity and time roles, missingness, duplicates, ranges, distributions, and observed coverage. Semantic inference is treated as a candidate explanation until it is confirmed.

Use Exploration to inspect a distribution, trend, or descriptive relationship before confirming a research design. Variable selections on the Exploration page are local to that page.

![Exploration with GDP growth selected and comparison indicators visible](../assets/screenshots/exploration.jpg)

## 2. Prepare data explicitly

Preparation actions are collected into a draft plan. The combined result can be previewed without replacing the active prepared data. Application requires explicit confirmation, a valid preview token, unchanged input context, and final constraint checks.

The design intentionally distinguishes:

- raw source data;
- the current prepared data;
- preparation recipes and history;
- the model-effective sample after lags, periods, and complete-case filtering.

## 3. Define the research question

A research design records:

- the question type;
- the outcome variable;
- focal explanatory variables;
- control variables;
- timing and lags;
- the sample window;
- included and excluded variables with rationale;
- data structure and method assumptions.

System defaults remain presets. They do not become a confirmed research design merely because they are available or statistically convenient.

![Confirmed WDI research design with GDP growth as the outcome and internet use as the focal variable](../assets/screenshots/research-design.jpg)

## 4. Select an analysis route

The route registry checks the combination of question and structure. For example:

- descriptive analysis is broadly available;
- continuous panel outcomes can use the full FE/TWFE ladder;
- cross-sectional association has a smaller model and validation path;
- time-series association and prediction remain partial;
- time-series scenario and causal routes are currently unsupported.

Method recommendations explain both the selected path and rejected alternatives.

## 5. Run and diagnose

An estimate is accompanied by sample accounting, fit metrics, uncertainty, model warnings, and relevant diagnostic tests. Association Analysis keeps the reference model (M0) and the most recently fitted adjustment (M1) in one comparison. Each row reports its own effective sample size.

In the WDI interface example, both models estimate the association between internet use and GDP growth. M0 uses heteroskedasticity-robust standard errors and 1,253 observations. M1 adds CPI inflation and clusters standard errors by economy. Its effective sample has 1,227 observations. [View the specification comparison](../assets/screenshots/association-analysis.jpg).

The separate [result summary](../examples/wdi-panel-demo/result-summary.json) records a two-way fixed-effects fit from the full demonstration dataset with a different specification.

Panel analysis can extend into estimator comparisons, clustered inference, Driscoll–Kraay checks, time stability, and a structured specification matrix.

Green means that no material issue was detected by the implemented check. Yellow means the result may be examined with an explicit limitation. Red means the current conclusion should not be published before the issue is addressed. These statuses are not probabilities and are not a substitute for judgment.

## 6. Keep interpretation types separate

QIP distinguishes four result families:

1. **Statistical association** — how variables move together or relate conditionally in a model.
2. **Fitted-change decomposition** — how a fitted change is algebraically allocated under a regression model.
3. **Predictive explanation** — how model features contribute to an out-of-sample prediction.
4. **Causal attribution** — an effect supported by an explicit identification strategy and its assumptions.

A predictive feature contribution is not a causal contribution. A scenario based on a conditional association is not automatically a policy effect.

## 7. Report the boundary

The conclusion layer carries the research design and evidence state into the report. A conclusion card states:

- what was found;
- whether the implemented evidence is green, yellow, or red;
- what the analysis can support;
- what it cannot support;
- the most useful next step.

If a focal design has not been confirmed, the report remains exploratory even when individual coefficients are statistically significant.
