"""SHAP explanations for the selected model."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from src import config, plots


def shap_values(pipeline, X_train, X_test):
    """Return (SHAP values in log-odds, transformed test features)."""
    prep, model = pipeline[:-1], pipeline[-1]
    background = pd.DataFrame(prep.transform(X_train))
    features = pd.DataFrame(prep.transform(X_test))
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(features))
    if values.ndim == 3:  # some tree models return one block per class
        values = values[..., 1]
    return values, features


def plot_summary(values, features, name):
    fig = plt.figure()
    shap.summary_plot(
        values, features, max_display=12, show=False, plot_size=(9, 5.5),
        rng=np.random.default_rng(config.SEED),
    )
    fig = plt.gcf()
    fig.axes[0].set_title(f"What drives the {name} churn predictions")
    return plots.save(fig, "explainability/shap_summary.png")
