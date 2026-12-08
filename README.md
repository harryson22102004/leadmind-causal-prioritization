# LeadMind — Causal Lead Prioritization

LeadMind is a synthetic case study in prioritizing business leads for an intervention such as onboarding assistance or a creator-partnership outreach program. It contrasts ordinary conversion propensity with estimated incremental treatment effect (uplift).

> **Data integrity and scope:** The data are synthetic and treatment is randomly assigned to make the demonstration auditable. This is not real Meta business data, not a Meta system, and not a claim that the model will identify real-world treatment effects. Real deployment requires a defensible experiment, consent and policy review, calibration, monitoring and human oversight.

## Why uplift instead of ordinary lead scoring?
A propensity model asks, "Who is likely to convert?" That can prioritize people who would convert without help. Uplift modelling asks, "For whom does the intervention change the outcome?" Under a constrained outreach budget, that distinction can improve incremental value.

## What is included
- Configurable synthetic randomized lead generator.
- Heterogeneous treatment-effect mechanism with known simulated treatment assignment.
- T-learner using separate control and treatment classifiers.
- Uplift-at-K, cumulative incremental-gain curve and inverse-propensity policy value.
- Comparison against treat-all and treat-none policies.
- Streamlit decision dashboard and exportable scored leads.
- Tests, data dictionary and model card.

## Quick start
Python 3.10+:

    git clone https://github.com/harryson22102004/leadmind-causal-prioritization
    cd leadmind-causal-prioritization
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    streamlit run app.py

Run tests:

    pytest

## Recommended evaluation protocol
1. Generate randomized synthetic data.
2. Split rows into train and untouched test sets.
3. Train a control outcome model and treatment outcome model using training data only.
4. Score test rows with predicted treatment-minus-control conversion probability.
5. Evaluate the targeting policy on the holdout test set.
6. Compare top-budget targeting against treat-all and treat-none using known assignment propensity.
7. Inspect business-segment diagnostics and uncertainty before proposing a policy.

## Metrics
- **Propensity:** predicted conversion probability under the observed training regime; not a causal score.
- **Uplift:** predicted P(Y=1 | T=1, X) minus P(Y=1 | T=0, X).
- **Uplift@K:** observed treated-versus-control conversion difference in the top K% ranked subset. It can be noisy for small samples.
- **Policy value:** inverse-propensity estimate of outcome under a policy that treats the selected top-K leads and leaves the rest untreated.
- **Incremental gain curve:** cumulative treated outcomes minus control outcomes reweighted by the overall treatment/control ratio.

## Important limitations
A T-learner can be biased or high-variance, especially with weak overlap, rare outcomes or small samples. The synthetic randomized generator has known treatment assignment; real-world observational data require defensible identification assumptions and methods. Never use sensitive characteristics or proxies without legal, ethical and fairness review. Evaluate calibration, subgroup uncertainty and downstream harm. Treat model output as decision support, not an automatic contact list.

## Next steps
Add cross-fitting, doubly robust learners, causal forests, confidence intervals from bootstrap resampling, policy constraints, fairness diagnostics, drift monitoring and a pre-registered online randomized validation.
