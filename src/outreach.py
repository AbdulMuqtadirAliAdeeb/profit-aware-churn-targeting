"""Split customers into a main outreach list, a training list and no contact.

The dataset does not record who accepted an offer, so acceptance cannot be
predicted. What can be computed is the acceptance rate an offer would need to
break even for each customer:

    needed_i = offer_cost / (P(churn_i) * value_i)

Customers who need no more than the assumed rate go to the main team. Those who
need up to twice that rate go to a training list for new staff. The rest are not
contacted.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, plots
from src.profit import Assumptions

MAIN, TRAINING, NONE = "Main team", "Training list", "No contact"
LISTS = [MAIN, TRAINING, NONE]
TRAINING_LIMIT = 2.0  # multiple of the assumed acceptance rate


def needed_acceptance(prob, monthly_charges, a: Assumptions):
    """Acceptance rate at which contacting each customer breaks even."""
    return a.offer_cost / (np.asarray(prob) * a.customer_value(monthly_charges))


def assign(prob, monthly_charges, a: Assumptions):
    needed = needed_acceptance(prob, monthly_charges, a)
    return np.select(
        [needed < a.acceptance_rate, needed < TRAINING_LIMIT * a.acceptance_rate],
        [MAIN, TRAINING], NONE,
    )


def summary(X, y, lists, a: Assumptions):
    """Size, churn and value of each list. Profit uses the full offer cost."""
    y = np.asarray(y)
    value = a.customer_value(X["MonthlyCharges"])
    rows = []
    for name in LISTS:
        m = lists == name
        rows.append(
            {
                "list": name,
                "customers": int(m.sum()),
                "share": m.mean(),
                "actual_churn_rate": y[m].mean(),
                "share_of_churners": y[m].sum() / y.sum(),
                "avg_monthly_charge": X["MonthlyCharges"][m].mean(),
                "profit_per_contact": (y * a.acceptance_rate * value - a.offer_cost)[m].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("list")


def break_even_cost(X, y, lists, a: Assumptions, rates=(0.05, 0.10, 0.15, 0.20, 0.30)):
    """Most that can be spent per training-list contact without losing money."""
    m = lists == TRAINING
    lost_value = (np.asarray(y) * a.customer_value(X["MonthlyCharges"]))[m].mean()
    return pd.Series(
        [r * lost_value for r in rates],
        index=pd.Index(rates, name="acceptance_rate"), name="break_even_cost",
    )


def missed_churners(X, y, lists):
    """Share of actual churners in each group who end up on each list.

    The offer is a benefit, so the fairness question is who would have left
    without being offered it.
    """
    churned = np.asarray(y) == 1
    rows = []
    for attribute in config.PROTECTED:
        for value in sorted(X[attribute].unique()):
            m = churned & (X[attribute] == value).to_numpy()
            rows.append(
                {"attribute": attribute, "group": value, "churners": int(m.sum()),
                 **{name: (lists[m] == name).mean() for name in LISTS}}
            )
    return pd.DataFrame(rows)


def save(table, costs, missed):
    out = config.OUTPUTS_DIR / "outreach"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "lists.csv")
    costs.round(2).to_csv(out / "training_break_even_cost.csv")
    missed.round(4).to_csv(out / "churners_by_group.csv", index=False)


def plot_missed(missed):
    """Where each group's churners end up."""
    labels = {("gender", "Female"): "Women", ("gender", "Male"): "Men",
              ("SeniorCitizen", 0): "Non-seniors", ("SeniorCitizen", 1): "Seniors"}
    names = [labels[(r.attribute, r.group)] for r in missed.itertuples()]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    left = np.zeros(len(missed))
    for name, color, ink in [(MAIN, plots.BLUE, "white"), (TRAINING, "#9dc8f7", plots.INK),
                             (NONE, "#d9d9d9", plots.INK)]:
        share = missed[name].to_numpy() * 100
        bars = ax.barh(names, share, left=left, color=color, edgecolor="white",
                       linewidth=2, height=0.6, label=name)
        ax.bar_label(bars, fmt="%.0f%%", label_type="center", color=ink)
        left += share
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of customers who actually churned (%)")
    ax.set_title("Which list do churners end up on?", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3)
    return plots.save(fig, "outreach/churners_by_group.png")
