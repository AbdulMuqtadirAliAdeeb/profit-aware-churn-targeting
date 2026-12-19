"""Chart styling and the exploratory charts."""
import matplotlib.pyplot as plt
import numpy as np

from src import config

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    }
)


def save(fig, relative_path):
    path = config.OUTPUTS_DIR / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return fig


def churn_rates(df):
    """Churn rate within each level of the most informative categorical features."""
    features = [
        ("Contract", "Contract"),
        ("InternetService", "Internet service"),
        ("PaymentMethod", "Payment method"),
        ("tenure_group", "Tenure (months)"),
        ("SeniorCitizen", "Senior citizen"),
        ("gender", "Gender"),
    ]
    overall = df[config.TARGET].mean() * 100
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for ax, (column, title) in zip(axes.flat, features):
        rates = df.groupby(column)[config.TARGET].mean() * 100
        if column == "SeniorCitizen":
            rates.index = ["No", "Yes"]
        rates = rates[::-1] if column == "tenure_group" else rates.sort_values()
        bars = ax.barh(rates.index.astype(str), rates, color=BLUE, height=0.6)
        ax.axvline(overall, color=MUTED, lw=1, ls="--", zorder=1)
        ax.bar_label(
            bars, fmt="%.0f%%", padding=3, color=INK, zorder=3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
        ax.set_title(title)
        ax.set_xlim(0, 55)
    for ax in axes[1]:
        ax.set_xlabel("Churn rate (%)")
    fig.suptitle(
        f"Churn rate by customer segment (dashed line: overall {overall:.1f}%)",
        x=0.01, ha="left",
    )
    fig.tight_layout()
    return save(fig, "eda/churn_rate_by_segment.png")


def numeric_distributions(df):
    """Distribution of each numeric feature for churned and retained customers."""
    labels = ["Tenure (months)", "Monthly charges ($)", "Total charges ($)"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, column, label in zip(axes, config.NUMERIC, labels):
        bins = np.histogram_bin_edges(df[column], bins=30)
        for value, name, color in [(0, "Stayed", BLUE), (1, "Churned", ORANGE)]:
            ax.hist(
                df.loc[df[config.TARGET] == value, column],
                bins=bins, density=True, histtype="step", lw=2, color=color, label=name,
            )
        ax.set_xlabel(label)
        ax.set_yticks([])
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper center")
    fig.suptitle("Churned customers are newer and pay more per month", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, "eda/numeric_distributions.png")
