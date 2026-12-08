# Evaluation protocol and metric interpretation

## Data split
The Streamlit app reserves a stratified holdout sample before fitting either outcome model. Model fitting uses only the training split. Metrics shown are computed on the holdout split.

## Uplift ranking
For each lead, the T-learner estimates a treatment outcome probability and a control outcome probability. Their difference is the predicted uplift score. Higher values rank leads for the simulated intervention.

## Top-K observed uplift
Within the top-K ranked rows, compare observed conversion rates between randomized treatment and control leads. Small selected sets can contain few units in one arm; the estimate is noisy and must be accompanied by interval estimates in production.

## Policy value
The app estimates the conversion rate under a deterministic top-K policy using inverse-propensity weighting. Its validity depends on correct known randomization probability, positivity, consistency and representative holdout data.

## Comparators
- Treat none: no lead receives the intervention.
- Treat all: every lead receives the intervention.
- Top-K: only the highest-ranked budget share receives the intervention.

## What not to conclude
Do not interpret synthetic uplift, Qini-style area, or policy-value differences as expected gains in real business settings. A prospective randomized experiment is needed to validate a real policy.
