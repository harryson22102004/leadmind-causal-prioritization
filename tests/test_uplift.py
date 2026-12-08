import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from leadmind.synthetic import generate_leads
from leadmind.uplift import TLearnerUplift, uplift_at_k, cumulative_gain_curve, qini_area
from leadmind.policy import evaluate_top_k_policy


FEATURES = ["activity_score", "platform_fit_score", "company_size", "tenure_months"]


def test_generator_is_reproducible_and_randomized():
    first = generate_leads(1000, seed=7)
    second = generate_leads(1000, seed=7)
    assert first.equals(second)
    assert 0.35 < first.treatment.mean() < 0.65


def test_t_learner_fits_and_predicts_finite_uplift():
    data = generate_leads(3000, seed=11)
    train, test = train_test_split(data, test_size=0.3, random_state=11, stratify=data.treatment)
    model = TLearnerUplift(n_estimators=30, min_samples_leaf=10).fit(train, FEATURES)
    scores = model.predict_uplift(test)
    assert len(scores) == len(test)
    assert np.isfinite(scores).all()


def test_uplift_at_k_returns_selected_sample_size():
    result = uplift_at_k([1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1],
                         [0.9, 0.8, 0.7, 0.6, 0.5, 0.4], k=0.5)
    assert result["n_selected"] == 3


def test_cumulative_gain_curve_is_ordered_and_finite():
    curve = cumulative_gain_curve([1, 0, 1, 0], [1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6])
    assert len(curve) == 4
    assert np.isfinite(curve.incremental_gain).all()
    assert np.isfinite(qini_area(curve))


def test_policy_value_compares_to_baselines():
    data = generate_leads(1200, seed=13)
    scores = data.activity_score.to_numpy()
    result = evaluate_top_k_policy(data, scores, budget_fraction=0.2, treatment_probability=0.5)
    assert result["treated_by_policy"] == 240
    assert set(["policy_value", "treat_all_value", "treat_none_value"]).issubset(result)


def test_invalid_uplift_fraction_raises():
    with pytest.raises(ValueError):
        uplift_at_k([1, 0], [1, 0], [0.1, 0.2], k=0)
