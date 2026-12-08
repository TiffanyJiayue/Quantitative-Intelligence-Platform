# Methodology

This document summarizes methods implemented in the private development workspace. It is a software-method map, not an external validation or endorsement of every empirical use.

## Data and sample construction

- CSV, Excel, Parquet, and JSON loading is implemented with pandas.
- Schema inference identifies candidate time, entity, panel, and field roles from values and metadata.
- Data quality distinguishes missingness, duplicate keys, impossible values, within-entity jumps, and pooled extreme observations.
- Preparation plans can filter periods, remove duplicates, remove fields, convert formats, trim or replace text, apply explicit interpolation under supported structures, and winsorize.
- Missing values are retained by default; model estimation uses the effective complete-case sample unless an explicit preparation policy changes the data.
- Model metadata records a data-content hash, random seed, library versions, and sample information.

## Association and econometrics

### Basic association workflow

The basic workflow adapts to continuous, binary, and count outcomes. Linear, logistic, or Poisson baselines are selected according to confirmed or inferred outcome semantics. Full panel fixed-effect analysis is currently limited to continuous outcomes.

### Registered estimators

- OLS with classical, HC1, HC3, or grouped covariance.
- Standardized OLS.
- RidgeCV and LassoCV with standardized features and cross-validated regularization.
- Pooled OLS.
- Entity fixed effects.
- Entity and time fixed effects (TWFE).
- Random effects.
- Hausman comparison of FE and RE.
- Mundlak correlated random effects.

Ridge and Lasso do not report classical standard errors or p-values. They are treated as regularized predictive or specification tools rather than as equivalent inferential estimators.

## Panel inference and diagnostics

Implemented checks include:

- variance inflation and condition-number evidence;
- Breusch–Pagan and White heteroskedasticity tests;
- Durbin–Watson and Breusch–Godfrey diagnostics where relevant;
- Wooldridge-style panel serial-correlation evidence;
- Pesaran CD cross-sectional-dependence evidence;
- ADF as auxiliary evidence and a CIPS panel unit-root implementation with Monte Carlo critical-value estimation;
- Jarque–Bera residual-shape evidence;
- influence-point and sample-to-parameter checks;
- within-estimator coefficient stability across time;
- clustered and Driscoll–Kraay covariance comparisons.

QIP reports both the raw diagnostic level and a protected level when the chosen covariance estimator directly addresses the detected issue. Protection of inference does not imply that functional-form or identification problems are solved.

## Robustness and evidence

For supported continuous panel designs, the specification matrix can compare:

- pooled OLS;
- entity FE;
- TWFE;
- TWFE with Driscoll–Kraay covariance;
- entity-specific linear trends;
- first differences;
- exclusion of automatically identified crisis periods;
- 1st/99th percentile winsorization.

Evidence is organized by dimensions rather than by treating specifications as independent votes. Dimensions include baseline inference, inference robustness, estimator agreement, sample sensitivity, functional form, trend and stationarity, time stability, and coefficient-specific diagnostics.

## Prediction

The project includes XGBoost and a separate prediction workflow for continuous and binary outcomes. Validation options include expanding-window time validation, grouped time validation, entity holdout, random cross-validation, and a chronological final holdout when a reliable time field is available.

Out-of-sample predictions are pooled before aggregate R² and RMSE are computed. SHAP is used for predictive explanation. Every predictive attribution carries the boundary that predictive contribution is not causal contribution.

## Attribution

QIP separates:

- unadjusted or standardized statistical association;
- regression fitted-change decomposition using `ΔX × β` and, for TWFE, entity and time effect components;
- SHAP-based predictive attribution;
- causal-effect attribution only when a causal result exists.

The regression decomposition is an accounting identity within the fitted model. It is not a decomposition of real-world causal contribution.

## Scenario analysis

Linear-model scenarios compute a fitted change and parameter-uncertainty interval. A sample-mean baseline reports a change only; an entity-and-period baseline can include estimated entity and time effects.

Support checks distinguish values inside the general sample range, values rare among peers or an entity's own history, and extrapolation beyond observed support. Evidence-card status separately determines whether a variable is suitable, cautionary, exploratory, or discouraged for scenario interpretation.

## Causal methods

Implemented estimators include:

- difference in differences;
- event studies with pre-treatment joint tests;
- regression adjustment;
- propensity-score matching;
- inverse-probability weighting;
- augmented inverse-probability weighting;
- synthetic control with placebo-style inference.

The availability of an estimator does not establish identification. Treatment construction, overlap, balance, parallel trends, spillovers, anticipation, interference, and unobserved confounding remain design questions.

## Interpretation limits

- Statistical significance is not treated as causal identification.
- Panel fixed effects do not remove time-varying confounding.
- Lagging a variable does not by itself solve reverse causality.
- A model scenario is not automatically a policy effect.
- Diagnostic tests have finite-sample and specification limitations.
- The current methodology has extensive internal tests but no external methodological certification recorded in this snapshot.
