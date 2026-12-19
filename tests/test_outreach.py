import numpy as np
import pytest

from src import outreach, profit
from src.profit import Assumptions

A = Assumptions(offer_cost=50, acceptance_rate=0.3, months_retained=12, margin=0.5)


def test_needed_acceptance_is_the_break_even_point():
    # $100 a month is worth $600, so 50 / (0.5 * 600) = 1/6.
    needed = outreach.needed_acceptance([0.5], [100], A)[0]
    assert needed == pytest.approx(1 / 6)
    at_needed = Assumptions(50, needed, 12, 0.5)
    assert profit.expected_gain([0.5], [100], at_needed)[0] == pytest.approx(0)


def test_lists_are_split_by_needed_acceptance():
    # Needed rates: 0.167, 0.417 and 0.833.
    lists = outreach.assign([0.5, 0.2, 0.1], [100, 100, 100], A)
    assert list(lists) == [outreach.MAIN, outreach.TRAINING, outreach.NONE]


def test_main_list_matches_the_profit_policy():
    rng = np.random.default_rng(0)
    prob, charges = rng.uniform(0.01, 0.99, 500), rng.uniform(18, 119, 500)
    main = outreach.assign(prob, charges, A) == outreach.MAIN
    np.testing.assert_array_equal(main, profit.expected_gain(prob, charges, A) > 0)
