# Synthetic data dictionary

| Column | Type | Meaning |
|---|---|---|
| lead_id | string | Synthetic unique row identifier |
| activity_score | float | Simulated recent product activity, 0–1 |
| platform_fit_score | float | Simulated fit score, 0–1 |
| company_size | float | Simulated company size, clipped positive |
| tenure_months | integer | Simulated relationship tenure |
| region | category | Broad synthetic region |
| segment | category | Creator, small business or publisher |
| treatment | 0/1 | Randomized outreach/intervention assignment |
| converted | 0/1 | Simulated binary outcome |
| treatment_probability | float | Known assignment probability |
| true_uplift_for_simulation_only | float | Data-generating treatment effect; never use as model feature |

The ground-truth uplift column is included solely to help validate the synthetic generator. It is excluded from the model features and is not a real-world observable.
