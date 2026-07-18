# src/train.py
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
from src import config


def split_by_account(df, seed=config.RANDOM_SEED, test_size=0.25):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df["account_id"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def train_model(train_df):
    # Note: categorical columns are passed with their native dtype (not cast to
    # pandas "category") and declared via `categorical_feature=` instead. LightGBM
    # stores the training-time category set on the pandas Categorical dtype when
    # present, and requires predict-time data to carry the identical dtype/category
    # set or it raises "train and valid dataset categorical_feature do not match."
    # Keeping native dtypes on both sides avoids that mismatch while still treating
    # the columns as categorical for splits.
    X = train_df[config.MVP_FEATURES].copy()
    y = train_df[config.TARGET].astype(int)
    pos = max(1, int(y.sum()))
    neg = int((~y.astype(bool)).sum())
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        scale_pos_weight=neg / pos, random_state=config.RANDOM_SEED,
        verbose=-1,
    )
    model.fit(X, y, categorical_feature=config.CATEGORICAL_FEATURES)
    return model


def main():
    df = pd.read_parquet(config.DATA_DIR / "training_wide.parquet")
    tr, te = split_by_account(df)
    model = train_model(tr)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_DIR / "churn_lgbm.pkl", "wb") as f:
        pickle.dump({"model": model, "features": config.MVP_FEATURES,
                     "categorical": config.CATEGORICAL_FEATURES}, f)
    proba = model.predict_proba(_cast(te))[:, 1]
    print(f"Entrenado. test churn rate={te[config.TARGET].mean():.1%}, "
          f"pred media={proba.mean():.3f}")


def _cast(df):
    # Kept native dtype (see note in train_model) so it stays consistent with the
    # data used at fit time and with tests/test_train.py, which calls
    # model.predict_proba(te[config.MVP_FEATURES]) directly with no casting.
    return df[config.MVP_FEATURES].copy()


if __name__ == "__main__":
    main()
