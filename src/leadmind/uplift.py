"""T-learner uplift model and ranking diagnostics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


class TLearnerUplift:
    """Two-model uplift estimator: one outcome model per treatment arm."""

    def __init__(self, n_estimators: int = 160, max_depth: int | None = 6,
                 min_samples_leaf: int = 30, random_state: int = 42):
        self.control_model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1
        )
        self.treatment_model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state + 1, n_jobs=-1
        )
        self.feature_columns: list[str] | None = None
        self.is_fitted = False

    def fit(self, frame: pd.DataFrame, feature_columns: list[str],
            treatment_col: str = "treatment", outcome_col: str = "converted"):
        if not feature_columns or any(col not in frame.columns for col in feature_columns):
            raise ValueError("feature_columns must exist in frame")
        if not {treatment_col, outcome_col}.issubset(frame.columns):
            raise ValueError("treatment and outcome columns are required")
        if not set(frame[treatment_col].unique()).issubset({0, 1}):
            raise ValueError("treatment must be binary 0/1")
        control = frame[frame[treatment_col] == 0]
        treated = frame[frame[treatment_col] == 1]
        if control[outcome_col].nunique() < 2 or treated[outcome_col].nunique() < 2:
            raise ValueError("each treatment arm must contain both outcome classes")
        self.control_model.fit(control[feature_columns], control[outcome_col])
        self.treatment_model.fit(treated[feature_columns], treated[outcome_col])
        self.feature_columns = list(feature_columns)
        self.is_fitted = True
        return self

    def predict_uplift(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.feature_columns is None:
            raise RuntimeError("model must be fitted before prediction")
        x = frame[self.feature_columns]
        p_control = self.control_model.predict_proba(x)[:, 1]
        p_treatment = self.treatment_model.predict_proba(x)[:, 1]
        return p_treatment - p_control


def uplift_at_k(outcomes, treatment, scores, k: float = 0.2) -> dict:
    """Observed treated-control outcome-rate difference among top-k ranked rows."""
    y = np.asarray(outcomes, dtype=int)
    t = np.asarray(treatment, dtype=int)
    s = np.asarray(scores, dtype=float)
    if not (len(y) == len(t) == len(s)) or len(y) == 0:
        raise ValueError("outcomes, treatment and scores must have equal non-zero length")
    if not 0 < k <= 1 or not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("k must be in (0,1] and treatment/outcomes must be binary")
    n_top = max(2, int(np.ceil(len(y) * k)))
    chosen = np.argsort(s)[::-1][:n_top]
    top_t, top_y = t[chosen], y[chosen]
    n_t, n_c = int((top_t == 1).sum()), int((top_t == 0).sum())
    rate_t = float(top_y[top_t == 1].mean()) if n_t else float("nan")
    rate_c = float(top_y[top_t == 0].mean()) if n_c else float("nan")
    effect = rate_t - rate_c if n_t and n_c else float("nan")
    return {"k": k, "n_selected": n_top, "treated_selected": n_t,
            "control_selected": n_c, "treatment_rate": rate_t,
            "control_rate": rate_c, "uplift": effect}


def cumulative_gain_curve(outcomes, treatment, scores) -> pd.DataFrame:
    """Cumulative incremental-gain curve for a randomized evaluation sample."""
    y = np.asarray(outcomes, dtype=float)
    t = np.asarray(treatment, dtype=int)
    s = np.asarray(scores, dtype=float)
    if not (len(y) == len(t) == len(s)) or len(y) == 0:
        raise ValueError("outcomes, treatment and scores must have equal non-zero length")
    n_t, n_c = int(t.sum()), int((t == 0).sum())
    if n_t == 0 or n_c == 0:
        raise ValueError("both treatment arms must be present")
    order = np.argsort(s)[::-1]
    y_sorted, t_sorted = y[order], t[order]
    cum_treated_success = np.cumsum((y_sorted * t_sorted))
    cum_control_success = np.cumsum((y_sorted * (1 - t_sorted)))
    gain = cum_treated_success - cum_control_success * (n_t / n_c)
    return pd.DataFrame({"fraction_targeted": np.arange(1, len(y) + 1) / len(y),
                         "incremental_gain": gain})


def qini_area(curve: pd.DataFrame) -> float:
    """Area under the cumulative gain curve, scaled by sample size."""
    if not {"fraction_targeted", "incremental_gain"}.issubset(curve.columns) or curve.empty:
        raise ValueError("curve must contain fraction_targeted and incremental_gain")
    x = np.r_[0.0, curve.fraction_targeted.to_numpy(dtype=float)]
    y = np.r_[0.0, curve.incremental_gain.to_numpy(dtype=float)]
    area = np.sum((y[:-1] + y[1:]) * np.diff(x) / 2.0)\n    return float(area / max(len(curve), 1))
