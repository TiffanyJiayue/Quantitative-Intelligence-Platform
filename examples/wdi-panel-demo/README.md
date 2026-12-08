# Compact WDI panel example

`sample-data.csv` is a small, human-inspectable subset of the World Bank World Development Indicators data used to illustrate QIP's panel-data structure.

## Contents

- Five economies: Brazil, Germany, Japan, South Africa, and the United States.
- Six years: 2018–2023.
- Thirty rows.
- Outcome example: annual GDP growth.
- Candidate explanatory fields: gross capital formation, CPI inflation, unemployment, and internet use.

The file is not large enough to support the full QIP robustness and evidence workflow. It should be used to understand field roles, entity-time indexing, missingness, and the difference between source data and a research design.

`result-summary.json` comes from the complete private development workspace and the full 50-economy demonstration dataset. It is not an expected result for `sample-data.csv`.

## Source and license

Source: World Bank, World Development Indicators.

- https://datacatalog.worldbank.org/search/dataset/0037712/world-development-indicators
- License: CC BY 4.0, subject to the World Bank source terms.

Please retain this attribution if the sample is redistributed.

## Suggested research exercise

1. Confirm `country_code` as the entity field and `year` as the time field.
2. Inspect the 2020 common shock before specifying a model.
3. Write a focused question before selecting variables.
4. Treat a one-period lag as a timing choice, not as proof against reverse causality.
5. Distinguish a conditional association from a causal effect.
