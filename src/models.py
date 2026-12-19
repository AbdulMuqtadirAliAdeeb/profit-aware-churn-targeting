"""Model definitions, hyperparameter search and the Keras neural network."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config
from src.data import make_preprocessor


class KerasMLP(ClassifierMixin, BaseEstimator):
    """Two-hidden-layer network with dropout and early stopping (scikit-learn API)."""

    def __init__(self, learning_rate=0.001, epochs=100, batch_size=32, patience=10,
                 seed=config.SEED):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed

    def fit(self, X, y):
        import keras

        keras.utils.set_random_seed(self.seed)
        self.classes_ = np.array([0, 1])
        self.model_ = keras.Sequential(
            [
                keras.Input(shape=(X.shape[1],)),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        self.model_.compile(
            optimizer=keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",
        )
        stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience, restore_best_weights=True
        )
        self.model_.fit(
            np.asarray(X, "float32"), np.asarray(y, "float32"),
            validation_split=0.2, epochs=self.epochs, batch_size=self.batch_size,
            callbacks=[stop], verbose=0,
        )
        return self

    def predict_proba(self, X):
        p = self.model_.predict(np.asarray(X, "float32"), verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def cv():
    return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)


def candidates():
    """Map each model name to (estimator, search space). None means no search."""
    seed = config.SEED
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=1),
            {
                "model__n_estimators": [300, 500],
                "model__max_depth": [6, 10, 14, None],
                "model__min_samples_leaf": [1, 3, 5, 10],
                "model__max_features": ["sqrt", 0.3],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1),
            {
                "model__n_estimators": [100, 300, 500],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [3, 5, 7],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.6, 0.8, 1.0],
            },
        ),
        "LightGBM": (
            LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1),
            {
                "model__n_estimators": [100, 300, 500],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [3, 5, 7],
                "model__num_leaves": [15, 31, 63],
            },
        ),
        "CatBoost": (
            CatBoostClassifier(
                random_state=seed, thread_count=1, verbose=0, allow_writing_files=False
            ),
            {
                "model__iterations": [100, 300, 500],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__depth": [4, 6, 8],
                "model__l2_leaf_reg": [1, 3, 5],
            },
        ),
        "Neural Network (MLP)": (KerasMLP(), None),
    }


def tune(name, X_train, y_train):
    """Return (pipeline, best parameters), tuned by cross-validated ROC AUC."""
    estimator, space = candidates()[name]
    pipeline = Pipeline([("prep", make_preprocessor(X_train)), ("model", estimator)])
    pipeline.set_output(transform="pandas") if name != "Neural Network (MLP)" else None
    if space is None:
        return pipeline.fit(X_train, y_train), {}
    size = int(np.prod([len(v) for v in space.values()]))
    search = RandomizedSearchCV(
        pipeline, space, n_iter=min(config.SEARCH_ITERATIONS, size),
        scoring="roc_auc", cv=cv(), n_jobs=config.N_JOBS, random_state=config.SEED,
    )
    search.fit(X_train, y_train)
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params
