"""Who is worth contacting with a retention offer?

Contacting a customer costs money whether or not they were going to leave. It
pays off only if they would have churned and they accept the offer. So the
expected gain from contacting customer i is

    P(churn_i) * acceptance_rate * value_i - offer_cost

where value_i is the margin earned from keeping that customer for a while.
The dataset has no offer costs, acceptance rates or margins: all of these are
assumptions, and `sensitivity` shows how the results move with them.
"""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src import config, plots


@dataclass(frozen=True)
class Assumptions:
    offer_cost: float = 50.0      # dollars per customer contacted
    acceptance_rate: float = 0.30  # share of contacted churners who stay
    months_retained: float = 12.0  # how long a saved customer stays
    margin: float = 0.50           # profit share of the monthly charge

    def customer_value(self, monthly_charges):
        return np.asarray(monthly_charges) * self.months_retained * self.margin


def expected_gain(prob, monthly_charges, a: Assumptions):
    """Expected profit from contacting each customer, before outcomes are known."""
    return np.asarray(prob) * a.acceptance_rate * a.customer_value(monthly_charges) - a.offer_cost


def campaign_gain(y, monthly_charges, contacted, a: Assumptions):
    """Profit per customer given who actually churned (0 if not contacted)."""
    saved = np.asarray(y) * a.acceptance_rate * a.customer_value(monthly_charges)
    return np.where(contacted, saved - a.offer_cost, 0.0)


def best_profit_threshold(y, prob, monthly_charges, a: Assumptions):
    """Single probability cut-off with the highest profit. Use training data only."""
    order = np.argsort(-np.asarray(prob), kind="stable")
    sorted_prob = np.asarray(prob)[order]
    everyone = np.ones(len(order), dtype=bool)
    total = np.cumsum(campaign_gain(y, monthly_charges, everyone, a)[order])
    # A cut-off cannot separate customers who share the same probability.
    total = np.where(np.append(np.diff(sorted_prob) != 0, True), total, -np.inf)
    best = int(np.argmax(total))
    return float(sorted_prob[best]) if total[best] > 0 else np.inf


def policies(X, prob, f1_threshold, profit_threshold, a: Assumptions):
    """Who each policy contacts."""
    prob = np.asarray(prob)
    return {
        "Contact everyone": np.ones(len(X), dtype=bool),
        "All month-to-month customers": (X["Contract"] == "Month-to-month").to_numpy(),
        "Model: best-F1 threshold": prob >= f1_threshold,
        "Model: best-profit threshold": prob >= profit_threshold,
        "Model: per-customer value": expected_gain(prob, X["MonthlyCharges"], a) > 0,
    }


MAIN = "Model: per-customer value"


def compare(X, y, contacts, a: Assumptions, n=2000):
    """Profit per 1,000 customers for each policy, with paired bootstrap intervals."""
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(X), (n, len(X)))
    y = np.asarray(y)
    gains = {k: campaign_gain(y, X["MonthlyCharges"], c, a) for k, c in contacts.items()}
    boot = {k: g[idx].mean(axis=1) * 1000 for k, g in gains.items()}
    rows = []
    for name, contacted in contacts.items():
        low, high = np.percentile(boot[name], [2.5, 97.5])
        d_low, d_high = np.percentile(boot[MAIN] - boot[name], [2.5, 97.5])
        rows.append(
            {
                "policy": name,
                "contacted": contacted.mean(),
                "churners_reached": contacted[y == 1].mean(),
                "profit_per_1000": gains[name].mean() * 1000,
                "low": low,
                "high": high,
                "main_policy_advantage": (gains[MAIN] - gains[name]).mean() * 1000,
                "advantage_low": d_low,
                "advantage_high": d_high,
            }
        )
    return pd.DataFrame(rows).set_index("policy")


def sensitivity(X, y, prob, costs=(25, 50, 75, 100), rates=(0.1, 0.2, 0.3, 0.4, 0.5),
                months=(6, 12, 24), margin=Assumptions.margin):
    """Profit of the per-customer policy as the assumptions change."""
    rows = []
    for m in months:
        for cost in costs:
            for rate in rates:
                a = Assumptions(cost, rate, m, margin)
                contacted = expected_gain(prob, X["MonthlyCharges"], a) > 0
                gain = campaign_gain(y, X["MonthlyCharges"], contacted, a)
                everyone = campaign_gain(
                    y, X["MonthlyCharges"], np.ones(len(X), dtype=bool), a
                )
                rows.append(
                    {
                        "months_retained": m, "offer_cost": cost, "acceptance_rate": rate,
                        "contacted": contacted.mean(),
                        "profit_per_1000": gain.mean() * 1000,
                        "contact_everyone_per_1000": everyone.mean() * 1000,
                    }
                )
    return pd.DataFrame(rows)


def calibration(y, prob, bins=10):
    """Predicted against actual churn rate in equal-sized risk groups."""
    frame = pd.DataFrame({"predicted": np.asarray(prob), "actual": np.asarray(y)})
    groups = pd.qcut(frame["predicted"], bins, labels=False, duplicates="drop")
    table = frame.groupby(groups).agg(
        customers=("actual", "size"), predicted=("predicted", "mean"),
        actual=("actual", "mean"),
    )
    gap = np.average((table.predicted - table.actual).abs(), weights=table.customers)
    return table, {"brier": brier_score_loss(y, prob), "mean_gap": float(gap)}


def save(comparison, grid, calibration_table, groups):
    out = config.OUTPUTS_DIR / "profit"
    out.mkdir(parents=True, exist_ok=True)
    comparison.round(4).to_csv(out / "policy_comparison.csv")
    grid.round(4).to_csv(out / "sensitivity.csv", index=False)
    calibration_table.round(4).to_csv(out / "calibration.csv", index=False)
    groups.round(4).to_csv(out / "rates_by_group.csv", index=False)


def plot_calibration(table, stats):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 0.85], [0, 0.85], color=plots.MUTED, lw=1, ls="--")
    ax.plot(table.predicted, table.actual, "o-", color=plots.BLUE, lw=2, ms=8)
    ax.set(xlabel="Predicted churn probability", ylabel="Actual churn rate")
    ax.set_title(f"Average gap: {stats['mean_gap'] * 100:.1f} percentage points")
    ax.grid()
    return plots.save(fig, "profit/calibration.png")


def plot_policies(comparison):
    t = comparison.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = [plots.BLUE if n == MAIN else "#9c9c9c" for n in t.index]
    ax.barh(t.index, t.profit_per_1000, color=colors, height=0.55)
    for i, (_, r) in enumerate(t.iterrows()):
        ax.plot([r.low, r.high], [i, i], color=plots.INK, lw=1.5)
        sign = "-" if r.profit_per_1000 < 0 else ""
        ax.annotate(
            f"{sign}${abs(r.profit_per_1000):,.0f} ({r.contacted:.0%} contacted)",
            (max(r.high, 0), i), (8, 0), textcoords="offset points", va="center",
        )
    ax.axvline(0, color=plots.MUTED, lw=1)
    ax.set_xlim(right=max(t.high.max() * 1.85, 1))
    ax.set_xlabel("Profit per 1,000 customers ($, line: 95% bootstrap interval)")
    ax.set_title("Campaign profit by targeting policy, test set")
    return plots.save(fig, "profit/policy_comparison.png")


def plot_sensitivity(grid):
    months = sorted(grid.months_retained.unique())
    fig, axes = plt.subplots(1, len(months), figsize=(13, 3.8), sharey=True)
    top = grid.profit_per_1000.max()
    for ax, m in zip(axes, months):
        t = grid[grid.months_retained == m].pivot(
            index="offer_cost", columns="acceptance_rate", values="profit_per_1000"
        )
        ax.imshow(t, cmap="Blues", vmin=0, vmax=top, aspect="auto")
        for (i, j), v in np.ndenumerate(t.to_numpy()):
            ax.text(j, i, f"{v / 1000:.1f}", ha="center", va="center",
                    color="white" if v > top * 0.55 else plots.INK)
        ax.set_xticks(range(t.shape[1]), [f"{c:.0%}" for c in t.columns])
        ax.set_yticks(range(t.shape[0]), [f"${c}" for c in t.index])
        ax.set_xlabel("Acceptance rate")
        ax.set_title(f"Saved customer stays {m} months")
    axes[0].set_ylabel("Offer cost")
    fig.suptitle("Profit per 1,000 customers ($ thousands), per-customer policy",
                 x=0.01, ha="left")
    fig.tight_layout()
    return plots.save(fig, "profit/sensitivity.png")
