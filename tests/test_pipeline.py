import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import config, data, evaluate, fairness


@pytest.fixture(scope="module")
def df():
    return data.load_clean()


@pytest.fixture(scope="module")
def parts(df):
    return data.split(df)


def test_cleaning(df):
    assert len(df) == 7032
    assert df.isna().sum().sum() == 0
    assert set(df[config.TARGET]) == {0, 1}
    assert "nan" not in set(df["tenure_group"])


def test_split_is_stratified_and_has_no_target_or_id(parts):
    X_train, X_test, y_train, y_test = parts
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert not {config.TARGET, "customerID"} & set(X_train.columns)


def test_scaler_is_fitted_on_training_rows_only(parts):
    X_train, X_test, _, _ = parts
    prep = data.make_preprocessor(X_train).fit(X_train)
    np.testing.assert_allclose(
        prep.named_transformers_["num"].mean_, X_train[config.NUMERIC].mean()
    )


def test_unseen_category_does_not_crash(parts):
    X_train, X_test, y_train, _ = parts
    model = Pipeline([("prep", data.make_preprocessor(X_train)),
                      ("model", LogisticRegression(max_iter=2000))]).fit(X_train, y_train)
    row = X_test.head(1).assign(PaymentMethod="Crypto")
    with pytest.warns(UserWarning):
        assert 0 <= model.predict_proba(row)[0, 1] <= 1


def test_threshold_maximises_f1():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.4, 0.35, 0.8])
    best = evaluate.scores(y, prob, evaluate.best_f1_threshold(y, prob))["f1"]
    assert best == max(evaluate.scores(y, prob, t)["f1"] for t in prob)


def test_aif360_metrics_match_rates_by_group(parts):
    """Guards against swapped or mixed-up groups."""
    _, X_test, _, y_test = parts
    pred = np.random.default_rng(0).integers(0, 2, len(X_test))
    groups = fairness.by_group(X_test, y_test, pred).set_index(["attribute", "group"])
    result = fairness.metrics(X_test, y_test, pred)
    for attribute, unprivileged, privileged in [
        ("gender", "Female", "Male"), ("SeniorCitizen", 1, 0)
    ]:
        u, p = groups.loc[(attribute, unprivileged)], groups.loc[(attribute, privileged)]
        row = result.loc[attribute]
        assert row.disparate_impact == pytest.approx(u.flagged_rate / p.flagged_rate)
        assert row.equal_opportunity_difference == pytest.approx(u.recall - p.recall)
