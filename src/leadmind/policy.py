"""Budget-constrained policy evaluation using known randomization propensity."""
from __future__ import annotations
import numpy as np
import pandas as pd


def evaluate_top_k_policy(frame: pd.DataFrame, scores, budget_fraction: float = 0.2,
                          treatment_probability: float = 0.5) -> dict:
    """Estimate policy value with inverse-propensity weighting on randomized test data.

    The policy treats the top-K scored rows and leaves all other rows untreated.
    The estimator assumes the known assignment probability is correct and positive.
    """
    required = {"treatment", "converted"}
    if not required.issubset(frame.columns):
        raise ValueError("frame must contain treatment and converted")
    if not 0 < budget_fraction <= 1 or not 0 < treatment_probability < 1:
        raise ValueError("budget_fraction and treatment_probability must be in (0,1]")
    s = np.asarray(scores, dtype=float)
    if len(s) != len(frame):
        raise ValueError("scores length must equal frame length")
    treatment = frame.treatment.to_numpy(dtype=int)
    outcome = frame.converted.to_numpy(dtype=float)
    if not np.isin(treatment, [0, 1]).all() or not np.isin(outcome, [0, 1]).all():
        raise ValueError("treatment and converted must be binary")
    n = len(frame)
    n_treat = max(1, int(np.ceil(n * budget_fraction)))
    selected = np.zeros(n, dtype=int)
    selected[np.argsort(s)[::-1][:n_treat]] = 1
    p = treatment_probability
    observed_policy_outcome = (
        selected * treatment * outcome / p
        + (1 - selected) * (1 - treatment) * outcome / (1 - p)
    )
    value = float(observed_policy_outcome.mean())
    treat_all_value = float((treatment * outcome / p).mean())
    control_all_value = float(((1 - treatment) * outcome / (1 - p)).mean())
    return {"policy_value": value, "treat_all_value": treat_all_value,
            "treat_none_value": control_all_value, "budget_fraction": budget_fraction,
            "treated_by_policy": int(selected.sum()), "n": n}
