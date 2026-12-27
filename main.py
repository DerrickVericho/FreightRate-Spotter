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
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
RAMP_DAYS = (20, 25, 30, 35, 40)  # candidates, chosen on the tuning folds only
DEFAULT_RAMP = 35  # what the tuning folds pick
LANE_SHRINK = 3
OUTLIER_LOG = 0.2  # |log error|; normal loads stay within 0.1, corrupted ones start near 0.8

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
    d["weight"] = d["weight"].abs()  # negative weights are sign errors: same magnitudes, same rates
    # market_index is almost a daily value (within-day std 0.025 vs 0.17 across days)
    d["market_index"] = d["market_index"].fillna(d.groupby("date")["market_index"].transform("mean"))
    d["equipment"] = pd.Categorical(d["equipment"], categories=EQUIPMENT)
    # Equipment, market index and coordinates must be known for every row, otherwise the model cannot predict.
    if d["equipment"].isna().any() or d["market_index"].isna().any() or d[GEO].isna().any().any():
        raise ValueError("unknown equipment, or missing market_index/coordinates after cleaning")

    d["log_distance"] = np.log(d["distance"])
    d["trend"] = (d["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    d["days_to_quarter_end"] = (d["date"].dt.to_period("Q").dt.end_time.dt.normalize() - d["date"]).dt.days
    lat1, lon1, lat2, lon2 = (np.radians(d[c]) for c in GEO)
    # Circuity Factor
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    d["detour"] = d["distance"] / (2 * 3958.8 * np.arcsin(np.sqrt(h))).clip(lower=1)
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
        ld = d["log_distance"]
        weight = d["weight"].fillna(self.weight_median) / 1e4
        columns = [
            ld, ld**2, ld**3, weight, weight**2,
            *[d["equipment"] == e for e in EQUIPMENT[1:]],
            *[d["date"].dt.day_of_week == k for k in range(1, 7)],
            *[d[c] / 100 for c in GEO], *[(d[c] / 100) ** 2 for c in GEO],
            d["trend"], d["market_index"],
            (1 - d["days_to_quarter_end"] / self.ramp_days).clip(lower=0),
        ]
        return np.column_stack([np.asarray(c, dtype=float) for c in columns])

    def fit(self, d: pd.DataFrame, rate: pd.Series) -> "RateModel":
        y = np.log(rate.to_numpy())
        self.weight_median = d["weight"].median()
        x = self._linear_features(d)
        keep = np.ones(len(d), dtype=bool)
        for cut in (0.4, OUTLIER_LOG):  # fit, drop corrupted prices, refit
            self.linear = LinearRegression().fit(x[keep], y[keep])
            keep = np.abs(y - self.linear.predict(x)) < cut
        self.linear = LinearRegression().fit(x[keep], y[keep])
        self.n_dropped = int((~keep).sum())

        kept, residual = d[keep], y[keep] - self.linear.predict(x[keep])
        self.trees = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=0,
        ).fit(kept[self.TREE_FEATURES], residual)
        residual = residual - self.trees.predict(kept[self.TREE_FEATURES])
        lanes = pd.Series(residual).groupby(kept["lane"].to_numpy()).agg(["sum", "count"])
        self.lane_effect = lanes["sum"] / (lanes["count"] + LANE_SHRINK)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        linear = self.linear.predict(self._linear_features(d))
        trees = self.trees.predict(d[self.TREE_FEATURES])
        lane = d["lane"].map(self.lane_effect).fillna(0.0).to_numpy()  # unseen lane -> 0
        return np.exp(linear + trees + lane)


def _rate_per_mile_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    rpm = (train["posted_rate"] / train["distance"]).groupby(train["equipment"], observed=True).median()
    return (test["equipment"].map(rpm).astype(float) * test["distance"]).to_numpy()


def _plain_boosting(train: pd.DataFrame, test: pd.DataFrame, extra: tuple[str, ...] = ()) -> np.ndarray:
    """Everything in one tree model: the obvious alternative to RateModel. Robust loss, raw outliers kept."""
    cols = [*RateModel.TREE_FEATURES, "market_index", "trend", "days_to_quarter_end", *extra]
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=400, learning_rate=0.05, min_samples_leaf=40, early_stopping=False, random_state=0
    )
    return np.exp(model.fit(train[cols], np.log(train["posted_rate"])).predict(test[cols]))


def _metrics(actual: pd.Series, predicted: np.ndarray, clean: np.ndarray) -> dict[str, float]:
    error = predicted - actual.to_numpy()
    pct = np.abs(error) / actual.to_numpy() * 100
    return {
        "MAE": np.abs(error).mean(), 
        "RMSE": np.sqrt((error**2).mean()), 
        "MAPE": pct.mean(),
        "MdAPE": np.median(pct),
        "clean_MAE": np.abs(error)[clean].mean(), 
        "clean_RMSE": np.sqrt((error[clean] ** 2).mean()),
        "clean_MAPE": pct[clean].mean(),
    }


def cross_validate(dev: pd.DataFrame) -> int:
    """Pick the ramp length on the tuning folds, then score every candidate on all folds."""
    def split(start: str, end: str):
        return dev[dev["date"] < start], dev[(dev["date"] >= start) & (dev["date"] < end)]

    tuning = {}
    for days in RAMP_DAYS:
        scores = []
        for _, start, end in FOLDS[:-1]:
            train, test = split(start, end)
            p = RateModel(days).fit(train, train["posted_rate"]).predict(test)
            scores.append(np.median(np.abs(p / test["posted_rate"].to_numpy() - 1)) * 100)
        tuning[days] = float(np.mean(scores))
    ramp = min(tuning, key=tuning.get)
    print("Tuning-fold MdAPE by ramp length:", {k: round(v, 3) for k, v in tuning.items()}, "-> using", ramp)

    rows, final = [], None
    for name, start, end in FOLDS:
        train, test = split(start, end)
        model = RateModel(ramp).fit(train, train["posted_rate"])
        ours = model.predict(test)
        # Score corrupted prices separately: no model can predict them, and they swamp MAE/RMSE.
        clean = np.abs(np.log(ours / test["posted_rate"].to_numpy())) < OUTLIER_LOG
        candidates = {
            "rate per mile": _rate_per_mile_baseline(train, test),
            "boosting only": _plain_boosting(train, test),
            "boosting only + quote_signal": _plain_boosting(train, test, ("quote_signal",)),
            "final model": ours,
        }
        for label, p in candidates.items():
            rows.append({"fold": name, "model": label, "n_train": len(train), "n_test": len(test),
                         "n_corrupted": int((~clean).sum()), **_metrics(test["posted_rate"], p, clean)})
        final = test[["load_id", "date", "pickup", "delivery", "distance", "posted_rate"]].assign(predicted=ours, clean=clean)
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.round(4).to_csv(RESULTS / "cv_metrics.csv", index=False)
    final.round({"posted_rate": 2, "predicted": 2}).to_csv(RESULTS / "holdout_predictions.csv", index=False)
    return ramp


# Custom for only december features (adjustment dataset has no coordinates or market_index, so we look them up from the labelled data)
def december_features(chart: pd.DataFrame, dev: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no coordinates or market_index: look both up from the provided data."""
    d = chart.drop(columns="predicted_rate")
    for side in ("pickup", "delivery"):
        geo = [f"{side}_lat", f"{side}_lon"]
        d = d.merge(dev.groupby(side)[geo].first(), left_on=side, right_index=True, how="left")
    d["market_index"] = d["date"].map(validation.groupby("date")["market_index"].mean())
    return prepare(d)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-cv", action="store_true", help=f"skip validation, use ramp = {DEFAULT_RAMP} days")
    args = parser.parse_args()

    dev, validation = load(DATA / "train-test.csv"), load(DATA / "validation.csv")
    train = prepare(dev)
    ramp = DEFAULT_RAMP if args.skip_cv else cross_validate(train)

    model = RateModel(ramp).fit(train, train["posted_rate"])
    print(f"Final fit on {len(train):,} loads, {model.n_dropped} corrupted prices dropped")

    template = pd.read_csv(DATA / "validation-predictions-template.csv")
    predicted = pd.Series(model.predict(prepare(validation)), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    template.to_csv("validation_predictions.csv", index=False)

    chart = pd.read_csv(DATA / "december-chart-inputs.csv")
    features = december_features(chart.assign(date=pd.to_datetime(chart["date"])), dev, validation)
    chart["predicted_rate"] = model.predict(features).round(2)
    chart.to_csv("december_predictions.csv", index=False)
    print("Wrote validation_predictions.csv and december_predictions.csv")


if __name__ == "__main__":
    main()
