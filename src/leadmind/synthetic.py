"""Generate a randomized synthetic lead dataset with heterogeneous effects."""
from __future__ import annotations
import numpy as np
import pandas as pd


def generate_leads(n: int = 20000, seed: int = 42, treatment_probability: float = 0.5) -> pd.DataFrame:
    """Generate an RCT-style synthetic dataset; features are intentionally non-sensitive."""
    if n < 500:
        raise ValueError("n must be at least 500")
    if not 0 < treatment_probability < 1:
        raise ValueError("treatment_probability must be between zero and one")
    rng = np.random.default_rng(seed)
    activity = rng.beta(2.0, 2.2, n)
    platform_fit = rng.beta(2.5, 2.0, n)
    company_size = rng.lognormal(mean=2.0, sigma=0.8, size=n).clip(1, 2000)
    tenure_months = rng.integers(0, 60, n)
    region = rng.choice(["north_america", "europe", "asia_pacific", "other"], n,
                        p=[0.35, 0.25, 0.30, 0.10])
    segment = rng.choice(["creator", "small_business", "publisher"], n, p=[0.35, 0.45, 0.20])

    logit = (-2.0 + 1.35 * activity + 1.05 * platform_fit
             - 0.24 * np.log1p(company_size) + 0.012 * tenure_months)
    base_probability = 1 / (1 + np.exp(-logit))
    # Treatment effect is deliberately heterogeneous and known by construction.
    true_uplift = (0.012 + 0.055 * (activity > 0.60)
                   + 0.035 * (platform_fit > 0.65)
                   - 0.012 * (activity < 0.20))
    true_uplift = np.clip(true_uplift, -0.02, 0.12)
    treatment = rng.binomial(1, treatment_probability, n)
    outcome_probability = np.clip(base_probability + treatment * true_uplift, 0.005, 0.98)
    converted = rng.binomial(1, outcome_probability)
    return pd.DataFrame({
        "lead_id": [f"lead_{i:07d}" for i in range(n)],
        "activity_score": activity,
        "platform_fit_score": platform_fit,
        "company_size": company_size,
        "tenure_months": tenure_months,
        "region": region,
        "segment": segment,
        "treatment": treatment,
        "converted": converted,
        "treatment_probability": treatment_probability,
        "true_uplift_for_simulation_only": true_uplift,
    })
