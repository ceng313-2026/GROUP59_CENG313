"""Models for the Hull Tactical Market Prediction project.

Every model follows the same interface so that baselines and the proposed
solution can be evaluated with the same walk-forward loop:

    model.fit(X_train, y_train)
    allocation = model.predict_allocation(X_val)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .utils import adjusted_sharpe, clip_allocation


class BaseAllocationModel:
    """Common interface for all models."""

    name = "base"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseAllocationModel":
        return self

    def predict_allocation(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class ConstantAllocation(BaseAllocationModel):
    """Always holds the same position (1.0 = buy-and-hold)."""

    def __init__(self, value: float = 1.0):
        self.value = float(value)
        self.name = f"constant_{self.value:g}"

    def predict_allocation(self, X: pd.DataFrame) -> np.ndarray:
        return clip_allocation(np.full(len(X), self.value))


def signal_to_allocation(pred, pred_std: float, strength: float = 0.5, center: float = 1.0) -> np.ndarray:
    """Map a predicted excess return to an allocation in [0, 2].

    The prediction is standardised by `pred_std` (the spread of the model's
    predictions on its training data), so `strength` has the same meaning
    for every model: allocation = center + strength * pred / pred_std.
    """
    pred = np.asarray(pred, dtype=float)
    if pred_std <= 0 or not np.isfinite(pred_std):
        return clip_allocation(np.full(len(pred), center))
    return clip_allocation(center + strength * pred / pred_std)


class RegressionAllocationModel(BaseAllocationModel):
    """Predicts next-day excess return with a regressor, then maps it to an allocation."""

    def __init__(self, estimator, name: str, strength: float = 0.5):
        self.estimator = estimator
        self.name = name
        self.strength = strength
        self.pred_std_ = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RegressionAllocationModel":
        self.estimator.fit(X, y)
        self.pred_std_ = float(np.std(self.estimator.predict(X)))
        return self

    def predict_returns(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=float)

    def predict_allocation(self, X: pd.DataFrame) -> np.ndarray:
        return signal_to_allocation(self.predict_returns(X), self.pred_std_, self.strength)


def make_ridge(alpha: float = 100.0, strength: float = 0.5) -> RegressionAllocationModel:
    """Ridge regression baseline with median imputation and standardisation."""
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha),
    )
    return RegressionAllocationModel(pipe, name=f"ridge_a{alpha:g}", strength=strength)


def make_lightgbm(strength: float = 0.5, **params) -> RegressionAllocationModel:
    """LightGBM baseline. LightGBM handles missing values natively."""
    from lightgbm import LGBMRegressor

    defaults = dict(
        n_estimators=300,
        learning_rate=0.02,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
    defaults.update(params)
    return RegressionAllocationModel(LGBMRegressor(**defaults), name="lightgbm", strength=strength)


def walk_forward_evaluate(
    model_factory,
    df: pd.DataFrame,
    features: list[str],
    splits,
    target: str = "market_forward_excess_returns",
) -> dict:
    """Train a fresh model on each fold and score it with the competition metric.

    `model_factory` is a function that returns a new, unfitted model.
    Returns the model name, per-fold scores and the out-of-fold allocations.
    """
    scores = []
    oof = pd.Series(np.nan, index=df.index, name="allocation")
    name = None

    for train_idx, val_idx in splits:
        model = model_factory()
        name = model.name
        train, val = df.iloc[train_idx], df.iloc[val_idx]

        model.fit(train[features], train[target])
        alloc = model.predict_allocation(val[features])

        oof.iloc[val_idx] = alloc
        scores.append(adjusted_sharpe(alloc, val["forward_returns"], val["risk_free_rate"]))

    return {"name": name, "scores": scores, "allocations": oof}


class VolatilityScaledModel(BaseAllocationModel):
    """Scales an allocation by a volatility forecast (volatility targeting).

    allocation = clip(base_allocation * multiplier * (reference_vol / forecast_vol) ** power, 0, 2)

    - `base`: a model whose allocation is scaled, or None for a constant base of 1
      (pure volatility targeting).
    - `vol_col`: column of X holding the volatility forecast for the next day.
    - `reference_vol`: median of the forecast on the training rows, so that a
      typical day keeps the base allocation.
    - `multiplier`: tunes the average exposure (higher = more invested).
    - `power`: strength of the volatility adjustment. 0 = no adjustment (base allocation
      only), 1 = full volatility targeting, values in between = partial adjustment.
    """

    def __init__(self, vol_col: str, base: BaseAllocationModel | None = None,
                 multiplier: float = 1.0, power: float = 1.0, name: str | None = None):
        self.vol_col = vol_col
        self.base = base
        self.multiplier = float(multiplier)
        self.power = float(power)
        self.reference_vol_ = None
        base_name = base.name if base is not None else "constant_1"
        self.name = name or f"volscaled_{base_name}_m{self.multiplier:g}_p{self.power:g}"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "VolatilityScaledModel":
        self.reference_vol_ = float(X[self.vol_col].median())
        if self.base is not None:
            self.base.fit(X, y)
        return self

    def predict_allocation(self, X: pd.DataFrame) -> np.ndarray:
        base_alloc = (
            np.ones(len(X)) if self.base is None else np.asarray(self.base.predict_allocation(X), dtype=float)
        )
        vol = X[self.vol_col].to_numpy(dtype=float)
        vol = np.where(np.isfinite(vol) & (vol > 0), vol, self.reference_vol_)
        scale = (self.reference_vol_ / vol) ** self.power
        return clip_allocation(base_alloc * self.multiplier * scale)

class FeatureSubsetModel(BaseAllocationModel):
    """Lets a model use only some of the columns it receives.

    Useful when a wrapper (e.g. `VolatilityScaledModel`) needs a column, such as the
    volatility forecast, that the wrapped model should not use as a feature.
    """

    def __init__(self, model: BaseAllocationModel, features: list[str]):
        self.model = model
        self.features = list(features)
        self.name = model.name

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureSubsetModel":
        self.model.fit(X[self.features], y)
        return self

    def predict_allocation(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_allocation(X[self.features])


def grid_search(make_model, param_grid: list[dict], df: pd.DataFrame, features: list[str],
                splits, target: str = "market_forward_excess_returns") -> pd.DataFrame:
    """Walk-forward evaluation of `make_model(**params)` for every parameter set.

    Returns one row per parameter set with the mean, std and minimum fold score,
    sorted by the mean score.
    """
    splits = list(splits)
    rows = []
    for params in param_grid:
        res = walk_forward_evaluate(lambda: make_model(**params), df, features, splits, target)
        scores = np.asarray(res["scores"])
        rows.append({**params, "mean": scores.mean(), "std": scores.std(ddof=1), "min": scores.min()})
    return pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)


def holdout_evaluate(model_factory, train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str],
                     target: str = "market_forward_excess_returns"):
    """Train once on `train_df`, score once on `test_df` with the competition metric.

    Returns the allocations on the test rows and a dict with the score and its details.
    """
    model = model_factory()
    model.fit(train_df[features], train_df[target])
    alloc = model.predict_allocation(test_df[features])
    score, details = adjusted_sharpe(alloc, test_df["forward_returns"], test_df["risk_free_rate"], return_details=True)
    return alloc, {"score": score, **details}