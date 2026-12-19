"""Group fairness of the selected model, by gender and by senior status.

The positive prediction is "flagged as likely to churn". Differences are
unprivileged minus privileged; the reference (privileged) groups are male
customers and non-senior customers.
"""
import logging
import warnings

import numpy as np
import pandas as pd

from src import config

REFERENCE = {"gender": "Male", "SeniorCitizen": 0}


def by_group(X, y, pred):
    """Rates for each group, computed separately for each protected attribute."""
    y, pred = np.asarray(y), np.asarray(pred)
    rows = []
    for attribute in config.PROTECTED:
        for value in sorted(X[attribute].unique()):
            m = (X[attribute] == value).to_numpy()
            rows.append(
                {
                    "attribute": attribute,
                    "group": value,
                    "customers": int(m.sum()),
                    "actual_churn_rate": y[m].mean(),
                    "flagged_rate": pred[m].mean(),
                    "recall": pred[m & (y == 1)].mean(),
                    "false_positive_rate": pred[m & (y == 0)].mean(),
                }
            )
    return pd.DataFrame(rows)


def metrics(X, y, pred):
    """Standard AIF360 group metrics for each protected attribute."""
    # AIF360 logs a warning for each optional extra that is not installed.
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from aif360.datasets import BinaryLabelDataset
        from aif360.metrics import ClassificationMetric
    logging.disable(logging.NOTSET)

    rows = []
    for attribute in config.PROTECTED:
        frame = pd.DataFrame(
            {
                "privileged": (X[attribute] == REFERENCE[attribute]).astype(int).to_numpy(),
                "label": np.asarray(y),
            }
        )
        truth = BinaryLabelDataset(
            df=frame, label_names=["label"], protected_attribute_names=["privileged"]
        )
        predicted = truth.copy()
        predicted.labels = np.asarray(pred, dtype=float).reshape(-1, 1)
        m = ClassificationMetric(
            truth, predicted,
            unprivileged_groups=[{"privileged": 0}],
            privileged_groups=[{"privileged": 1}],
        )
        rows.append(
            {
                "attribute": attribute,
                "disparate_impact": m.disparate_impact(),
                "statistical_parity_difference": m.statistical_parity_difference(),
                "equal_opportunity_difference": m.equal_opportunity_difference(),
                "average_odds_difference": m.average_odds_difference(),
            }
        )
    return pd.DataFrame(rows).set_index("attribute")


def save(groups, table):
    out = config.OUTPUTS_DIR / "fairness"
    out.mkdir(parents=True, exist_ok=True)
    groups.round(4).to_csv(out / "rates_by_group.csv", index=False)
    table.round(4).to_csv(out / "fairness_metrics.csv")
