"""Load, clean and split the Telco churn data, and build the preprocessor."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_clean(path=config.RAW_DATA) -> pd.DataFrame:
    """Return the cleaned dataset with a 0/1 target and a tenure band."""
    df = pd.read_csv(path)
    # 11 customers with tenure 0 have a blank TotalCharges: never billed, so dropped.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    df[config.TARGET] = df[config.TARGET].map({"No": 0, "Yes": 1})
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 60, 72],
        labels=["1-12", "13-24", "25-48", "49-60", "61-72"],
    ).astype(str)
    return df


def split(df: pd.DataFrame):
    """Stratified 80/20 split. The test set is only used for the final evaluation."""
    X = df.drop(columns=[config.TARGET, "customerID"])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
    )


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns and one-hot encode the rest.

    It is fitted inside each model's pipeline, so every cross-validation fold
    learns its scaling from its own training rows only.
    """
    categorical = [c for c in X.columns if c not in config.NUMERIC]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), config.NUMERIC),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
