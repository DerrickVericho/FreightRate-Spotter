"""Freight rate model: validate on rolling time folds, refit on all labelled data, write predictions.

python main.py                 # validation report + both prediction files
python main.py --skip-cv       # only refit and predict
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

DATA = Path("data")
RESULTS = Path("results")
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
EARTH_RADIUS_MILES = 3958.8
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Model settings
RAMP_DAYS = (20, 25, 30, 35, 40)  # candidates, chosen on the tuning folds only
DEFAULT_RAMP = 35  # what the tuning folds pick
LANE_SHRINK = 3  # pulls lanes with few loads toward zero
# |log error|: normal loads stay within 0.1, corrupted ones start near 0.8
OUTLIER_LOG = 0.2

# (name, train before, test before). Each test window is two months, like Nov-Dec.
FOLDS = [
    ("tune: May-Jun", "2025-05-01", "2025-07-01"),
    ("tune: Jul-Aug", "2025-07-01", "2025-09-01"),
    ("final: Sep-Oct", "2025-09-01", "2025-11-01"),
]


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


# Data Preparation
def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean raw columns and add features. Uses no target and nothing from other files."""
    d = frame.copy()

    # Negative weights are sign errors: same magnitudes, same rates
    d["weight"] = d["weight"].abs()

    # market_index is almost a daily value (within-day std 0.025 vs 0.17 across days)
    daily_index = d.groupby("date")["market_index"].transform("mean")
    d["market_index"] = d["market_index"].fillna(daily_index)

    # Equipment, market index and coordinates must be known for every row,
    # otherwise the model cannot predict.
    d["equipment"] = pd.Categorical(d["equipment"], categories=EQUIPMENT)
    if d[["equipment", "market_index", *GEO]].isna().any().any():
        raise ValueError(
            "unknown equipment, or missing market_index/coordinates after cleaning"
        )

    # Time features
    quarter_end = d["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    d["trend"] = (d["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    d["days_to_quarter_end"] = (quarter_end - d["date"]).dt.days

    # Circuity Factor: driven distance / straight-line distance (haversine, in miles)
    lat1, lon1, lat2, lon2 = (np.radians(d[c]) for c in GEO)
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    straight_line = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(h))
    d["detour"] = d["distance"] / straight_line.clip(lower=1)

    d["log_distance"] = np.log(d["distance"])
    d["lane"] = d["pickup"] + ">" + d["delivery"]
    return d


class RateModel:
    """log(rate) = linear part (distance, equipment, time) + boosted residual + shrunken lane mean.

    The linear part owns everything that changes with the date, because trees cannot
    extrapolate a trend past the last training day. The trees only see load features.
    """

    TREE_FEATURES = ["distance", "weight", "equipment", "detour", *GEO]

    def __init__(self, ramp_days: int = DEFAULT_RAMP):
        self.ramp_days = ramp_days

    def _linear_features(self, d: pd.DataFrame) -> np.ndarray:
        """Input table for the linear part. The last three columns are the time effects."""
        distance = d["log_distance"]
        weight = d["weight"].fillna(self.weight_median) / 1e4
        weekday = d["date"].dt.day_of_week
        ramp = (1 - d["days_to_quarter_end"] / self.ramp_days).clip(lower=0)

        columns = [
            # Load
            distance,
            distance**2,
            distance**3,
            weight,
            weight**2,
            *[d["equipment"] == name for name in EQUIPMENT[1:]],
            # Day of week
            *[weekday == day for day in range(1, 7)],
            # Location
            *[d[c] / 100 for c in GEO],
            *[(d[c] / 100) ** 2 for c in GEO],
            # Time
            d["trend"],
            d["market_index"],
            ramp,
        ]
        return np.column_stack([np.asarray(c, dtype=float) for c in columns])

    def fit(self, d: pd.DataFrame, rate: pd.Series) -> "RateModel":
        y = np.log(rate.to_numpy())
        self.weight_median = d["weight"].median()

        # 1. Linear part: fit, drop corrupted prices, refit
        x = self._linear_features(d)
        keep = np.ones(len(d), dtype=bool)
        for cut in (0.4, OUTLIER_LOG):
            self.linear = LinearRegression().fit(x[keep], y[keep])
            keep = np.abs(y - self.linear.predict(x)) < cut
        self.linear = LinearRegression().fit(x[keep], y[keep])
        self.n_dropped = int((~keep).sum())

        # 2. Trees: learn what the linear part missed
        kept = d[keep]
        residual = y[keep] - self.linear.predict(x[keep])
        self.trees = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=0,
        )
        self.trees.fit(kept[self.TREE_FEATURES], residual)

        # 3. Lane correction: shrunken mean of what is still left
        residual = residual - self.trees.predict(kept[self.TREE_FEATURES])
        lanes = pd.Series(residual).groupby(kept["lane"].to_numpy())
        self.lane_effect = lanes.sum() / (lanes.count() + LANE_SHRINK)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        linear = self.linear.predict(self._linear_features(d))
        trees = self.trees.predict(d[self.TREE_FEATURES])
        # A lane never seen in training gets no correction
        lane = d["lane"].map(self.lane_effect).fillna(0.0).to_numpy()
        return np.exp(linear + trees + lane)


def _rate_per_mile_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile for each equipment type, times the distance."""
    rate_per_mile = train["posted_rate"] / train["distance"]
    typical = rate_per_mile.groupby(train["equipment"], observed=True).median()
    return (test["equipment"].map(typical).astype(float) * test["distance"]).to_numpy()


def _plain_boosting(
    train: pd.DataFrame, test: pd.DataFrame, extra: tuple[str, ...] = ()
) -> np.ndarray:
    """Everything in one tree model: the obvious alternative to RateModel. Robust loss, raw outliers kept."""
    features = [
        *RateModel.TREE_FEATURES,
        "market_index",
        "trend",
        "days_to_quarter_end",
        *extra,
    ]
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=400,
        learning_rate=0.05,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=0,
    )
    model.fit(train[features], np.log(train["posted_rate"]))
    return np.exp(model.predict(test[features]))


def _metrics(
    actual: pd.Series, predicted: np.ndarray, clean: np.ndarray
) -> dict[str, float]:
    """Errors on all loads, and on normally priced loads only (clean_*)."""
    error = np.abs(predicted - actual.to_numpy())
    pct = error / actual.to_numpy() * 100

    return {
        "MAE": error.mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "MAPE": pct.mean(),
        "MdAPE": np.median(pct),
        "clean_MAE": error[clean].mean(),
        "clean_RMSE": np.sqrt((error[clean] ** 2).mean()),
        "clean_MAPE": pct[clean].mean(),
    }


def _split(
    dev: pd.DataFrame, start: str, end: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on everything before start, test on start up to (not including) end."""
    train = dev[dev["date"] < start]
    test = dev[(dev["date"] >= start) & (dev["date"] < end)]
    return train, test


def _choose_ramp(dev: pd.DataFrame) -> int:
    """Pick the ramp length with the lowest error on the tuning folds."""
    tuning = {}
    for days in RAMP_DAYS:
        scores = []
        for _, start, end in FOLDS[:-1]:  # the final fold is never used to choose
            train, test = _split(dev, start, end)
            predicted = RateModel(days).fit(train, train["posted_rate"]).predict(test)
            pct = np.abs(predicted / test["posted_rate"].to_numpy() - 1) * 100
            scores.append(np.median(pct))
        tuning[days] = float(np.mean(scores))

    best = min(tuning, key=tuning.get)
    rounded = {days: round(score, 3) for days, score in tuning.items()}
    print("Tuning-fold MdAPE by ramp length:", rounded, "-> using", best)
    return best


def cross_validate(dev: pd.DataFrame) -> int:
    """Pick the ramp length on the tuning folds, then score every candidate on all folds."""
    ramp = _choose_ramp(dev)

    rows = []
    for fold, start, end in FOLDS:
        train, test = _split(dev, start, end)
        actual = test["posted_rate"]
        ours = RateModel(ramp).fit(train, train["posted_rate"]).predict(test)

        # Score corrupted prices separately: no model can predict them, and they swamp MAE/RMSE.
        clean = np.abs(np.log(ours / actual.to_numpy())) < OUTLIER_LOG

        candidates = {
            "rate per mile": _rate_per_mile_baseline(train, test),
            "boosting only": _plain_boosting(train, test),
            "boosting only + quote_signal": _plain_boosting(
                train, test, ("quote_signal",)
            ),
            "final model": ours,
        }
        for name, predicted in candidates.items():
            rows.append(
                {
                    "fold": fold,
                    "model": name,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_corrupted": int((~clean).sum()),
                    **_metrics(actual, predicted, clean),
                }
            )

    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))

    # After the loop, test/ours/clean belong to the last fold: the Sep-Oct holdout
    columns = ["load_id", "date", "pickup", "delivery", "distance", "posted_rate"]
    holdout = test[columns].assign(predicted=ours, clean=clean)
    holdout = holdout.round({"posted_rate": 2, "predicted": 2})

    RESULTS.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS / "cv_metrics.csv", index=False)
    holdout.to_csv(RESULTS / "holdout_predictions.csv", index=False)
    return ramp


# Custom for only december features (adjustment dataset has no coordinates or
# market_index, so we look them up from the provided data)
def december_features(
    chart: pd.DataFrame, dev: pd.DataFrame, validation: pd.DataFrame
) -> pd.DataFrame:
    """The chart file has no coordinates or market_index: look both up from the provided data."""
    d = chart.drop(columns="predicted_rate")

    for side in ("pickup", "delivery"):
        columns = [f"{side}_lat", f"{side}_lon"]
        coordinates = dev.groupby(side)[columns].first()
        d = d.merge(coordinates, left_on=side, right_index=True, how="left")

    daily_index = validation.groupby("date")["market_index"].mean()
    d["market_index"] = d["date"].map(daily_index)
    return prepare(d)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help=f"skip validation, use ramp = {DEFAULT_RAMP} days",
    )
    args = parser.parse_args()

    # 1. Load and validate
    dev = load(DATA / "train-test.csv")
    validation = load(DATA / "validation.csv")
    train = prepare(dev)
    ramp = DEFAULT_RAMP if args.skip_cv else cross_validate(train)

    # 2. Refit on all labelled data
    model = RateModel(ramp).fit(train, train["posted_rate"])
    print(
        f"Final fit on {len(train):,} loads, {model.n_dropped} corrupted prices dropped"
    )

    # 3. Predict the 12,000 November-December loads
    predicted = model.predict(prepare(validation))
    rate_by_load = pd.Series(predicted, index=validation["load_id"])
    template = pd.read_csv(DATA / "validation-predictions-template.csv")
    template["predicted_rate"] = template["load_id"].map(rate_by_load).round(2)
    template.to_csv("validation_predictions.csv", index=False)

    # 4. Predict the 31 December chart rows
    chart = pd.read_csv(DATA / "december-chart-inputs.csv")
    dated = chart.assign(date=pd.to_datetime(chart["date"]))
    features = december_features(dated, dev, validation)
    chart["predicted_rate"] = model.predict(features).round(2)
    chart.to_csv("december_predictions.csv", index=False)

    print("Wrote validation_predictions.csv and december_predictions.csv")


if __name__ == "__main__":
    main()
