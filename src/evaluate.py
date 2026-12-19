"""Train every model, choose one by cross-validation, then score the test set."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import cross_val_predict

from src import config, plots
from src.models import candidates, cv, tune


def best_f1_threshold(y, prob):
    """Probability cut-off that maximises F1."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def scores(y, prob, threshold):
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def bootstrap_auc_interval(y, prob, n=2000):
    """95% percentile bootstrap interval for ROC AUC."""
    rng = np.random.default_rng(config.SEED)
    y, prob = np.asarray(y), np.asarray(prob)
    samples = []
    while len(samples) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            samples.append(roc_auc_score(y[idx], prob[idx]))
    return tuple(float(v) for v in np.percentile(samples, [2.5, 97.5]))


def train_all(X_train, y_train, verbose=True):
    """Tune each model and pick its threshold, using training data only."""
    results = {}
    for name in candidates():
        pipeline, params = tune(name, X_train, y_train)
        oof = cross_val_predict(
            clone(pipeline), X_train, y_train, cv=cv(), method="predict_proba"
        )[:, 1]
        results[name] = {
            "pipeline": pipeline,
            "params": params,
            "oof_prob": oof,
            "cv_auc": roc_auc_score(y_train, oof),
            "threshold": best_f1_threshold(y_train, oof),
        }
        if verbose:
            print(f"{name:<22} CV ROC AUC {results[name]['cv_auc']:.4f}  {params}")
    return results


def select(results):
    """The model with the best cross-validated ROC AUC. The test set plays no part."""
    return max(results, key=lambda name: results[name]["cv_auc"])


def evaluate_all(results, X_test, y_test):
    """Score every model once on the held-out test set."""
    rows = []
    for name, r in results.items():
        r["test_prob"] = r["pipeline"].predict_proba(X_test)[:, 1]
        low, high = bootstrap_auc_interval(y_test, r["test_prob"])
        default = scores(y_test, r["test_prob"], 0.5)
        rows.append(
            {
                "model": name,
                "cv_auc": r["cv_auc"],
                "test_auc": roc_auc_score(y_test, r["test_prob"]),
                "test_auc_low": low,
                "test_auc_high": high,
                "threshold": r["threshold"],
                **scores(y_test, r["test_prob"], r["threshold"]),
                "recall_at_0.5": default["recall"],
                "f1_at_0.5": default["f1"],
            }
        )
    table = pd.DataFrame(rows).set_index("model").sort_values("cv_auc", ascending=False)
    return table


def save_results(results, table, selected):
    config.MODELS_DIR.mkdir(exist_ok=True)
    out = config.OUTPUTS_DIR / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "model_comparison.csv")
    joblib.dump(
        {"pipeline": results[selected]["pipeline"],
         "threshold": results[selected]["threshold"]},
        config.MODELS_DIR / "churn_model.joblib",
    )
    summary = {
        "selected_model": selected,
        "threshold": round(results[selected]["threshold"], 4),
        "best_params": {name: r["params"] for name, r in results.items()},
    }
    (out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")


def plot_auc(table, selected):
    """Test ROC AUC with 95% intervals, showing how closely the models overlap."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (name, row) in enumerate(t.iterrows()):
        color = plots.BLUE if name == selected else plots.MUTED
        ax.plot([row.test_auc_low, row.test_auc_high], [i, i], color=color, lw=2)
        ax.plot(row.test_auc, i, "o", color=color, ms=9)
        ax.annotate(f"{row.test_auc:.3f}", (row.test_auc, i), (0, 9),
                    textcoords="offset points", ha="center")
    ax.set_yticks(range(len(t)),
                  [f"{n} (selected)" if n == selected else n for n in t.index])
    ax.set_ylim(-0.5, len(t) - 0.3)
    ax.set_xlabel("Test ROC AUC (bar: 95% bootstrap interval)")
    ax.grid(axis="x")
    ax.set_title("All six models perform about equally well")
    return plots.save(fig, "evaluation/model_comparison.png")


def plot_selected(results, selected, y_test):
    """ROC curve and confusion matrix for the selected model."""
    r = results[selected]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    fpr, tpr, _ = roc_curve(y_test, r["test_prob"])
    left.plot(fpr, tpr, color=plots.BLUE, lw=2)
    left.plot([0, 1], [0, 1], color=plots.MUTED, lw=1, ls="--")
    left.set(xlabel="False positive rate", ylabel="True positive rate")
    left.set_title(f"ROC curve (AUC {roc_auc_score(y_test, r['test_prob']):.3f})")
    left.grid()

    cm = confusion_matrix(y_test, r["test_prob"] >= r["threshold"])
    right.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.2)
    for (i, j), value in np.ndenumerate(cm):
        right.text(j, i, f"{value:,}", ha="center", va="center", fontsize=14,
                   color="white" if value > cm.max() * 0.6 else plots.INK)
    right.set_xticks([0, 1], ["Stay", "Churn"])
    right.set_yticks([0, 1], ["Stayed", "Churned"])
    right.set(xlabel="Predicted", ylabel="Actual")
    right.set_title(f"Confusion matrix (threshold {r['threshold']:.2f})")
    fig.suptitle(f"{selected} on the held-out test set", x=0.01, ha="left")
    fig.tight_layout()
    return plots.save(fig, "evaluation/selected_model.png")
