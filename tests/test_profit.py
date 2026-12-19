import numpy as np
import pandas as pd
import pytest

from src import profit
from src.profit import Assumptions

A = Assumptions(offer_cost=50, acceptance_rate=0.3, months_retained=12, margin=0.5)


def test_gain_worked_by_hand():
    # $100 a month is worth 100 * 12 * 0.5 = $600; 0.5 * 0.3 * 600 - 50 = $40.
    assert profit.expected_gain([0.5], [100], A)[0] == pytest.approx(40)
    # Churner: 0.3 * 600 - 50. Loyal customer: -50. Not contacted: 0.
    gain = profit.campaign_gain([1, 0, 1], [100] * 3, np.array([True, True, False]), A)
    np.testing.assert_allclose(gain, [130, -50, 0])


def test_profit_threshold_beats_every_other_threshold():
    rng = np.random.default_rng(0)
    prob = rng.random(300).round(2)  # rounding creates ties
    y = (rng.random(300) < prob).astype(int)
    charges = rng.uniform(20, 120, 300)

    def total(t):
        return profit.campaign_gain(y, charges, prob >= t, A).sum()

    best = total(profit.best_profit_threshold(y, prob, charges, A))
    assert best == pytest.approx(max(total(t) for t in np.unique(prob)))


def test_nobody_is_contacted_when_the_offer_can_never_pay():
    a = Assumptions(offer_cost=10_000)
    assert profit.best_profit_threshold([1, 0], [0.9, 0.1], [100, 100], a) == np.inf
    assert (profit.expected_gain([1.0], [118], a) < 0).all()


def test_compare_is_paired_against_the_main_policy():
    X = pd.DataFrame({"MonthlyCharges": [100.0, 50, 80, 20],
                      "Contract": ["Month-to-month", "One year"] * 2})
    contacts = profit.policies(X, [0.9, 0.2, 0.6, 0.1], 0.5, 0.5, A)
    table = profit.compare(X, [1, 0, 1, 0], contacts, A, n=50)
    assert table.loc[profit.MAIN, "main_policy_advantage"] == 0
