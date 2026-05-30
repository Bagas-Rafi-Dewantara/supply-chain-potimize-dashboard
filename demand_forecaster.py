"""
demand_forecaster.py
====================
Demand-forecasting module for the Supply Chain Optimization Dashboard.

Wraps Facebook Prophet to produce per-SKU×Location 90-day forward forecasts
with hold-out validation accuracy metrics (MAE, RMSE, MAPE).

Design decisions
----------------
* **Class-based**: ``DemandForecaster`` owns loading, training, validation,
  and persistence – no scattered global state.
* **Fail-soft per combination**: one bad time-series never aborts the whole run.
* **Structured logging**: every stage emits timestamped INFO/WARNING messages
  so long-running CI jobs are easy to tail.
* **Config dataclass**: all hyper-parameters in ``ForecasterConfig``.

Author : [Your Name]
License: MIT
"""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="prophet")

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ForecasterConfig:
    """Hyper-parameters and I/O paths for demand forecasting."""

    data_path: str = "data/"
    output_path: str = "dashboard_data/"

    # Prophet settings
    forecast_horizon_days: int = 90
    validation_days: int = 30
    yearly_seasonality: bool = True
    weekly_seasonality: bool = True
    daily_seasonality: bool = False

    # Minimum data points before Prophet is allowed to fit
    min_train_rows: int = 30

    # Column names in the raw CSV
    date_col: str = "date"
    units_col: str = "units_sold"
    product_col: str = "product_id"
    location_col: str = "location_id"


# ---------------------------------------------------------------------------
# Accuracy helpers
# ---------------------------------------------------------------------------
def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error (ignores zero-actual rows to avoid ÷0)."""
    mask = actual > 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def calculate_accuracy_metrics(
    actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """Return MAE, RMSE, and MAPE for *actual* vs *predicted* arrays."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": _mape(actual, predicted),
    }


# ---------------------------------------------------------------------------
# Forecaster class
# ---------------------------------------------------------------------------
class DemandForecaster:
    """
    Train Prophet models per product×location and emit forward forecasts.

    Parameters
    ----------
    config : ForecasterConfig, optional
        All tuneable settings.  Defaults are production-ready.

    Example
    -------
    >>> fc = DemandForecaster()
    >>> forecasts, metrics = fc.forecast_all_demands()
    >>> fc.save_forecasts_and_metrics(forecasts, metrics)
    """

    def __init__(self, config: Optional[ForecasterConfig] = None) -> None:
        self.cfg = config or ForecasterConfig()
        os.makedirs(self.cfg.output_path, exist_ok=True)
        self.demand_df: pd.DataFrame = self._load_demand()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def _load_demand(self) -> pd.DataFrame:
        """Load and sanitise historical demand CSV."""
        path = os.path.join(self.cfg.data_path, "demand.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"demand.csv not found at '{path}'.  "
                "Run data_generator.py first."
            )

        df = pd.read_csv(path)
        original = len(df)

        df[self.cfg.date_col] = pd.to_datetime(df[self.cfg.date_col], errors="coerce")
        df[self.cfg.units_col] = (
            pd.to_numeric(df[self.cfg.units_col], errors="coerce").fillna(0).astype(int)
        )
        df.dropna(
            subset=[self.cfg.date_col, self.cfg.product_col, self.cfg.location_col],
            inplace=True,
        )

        dropped = original - len(df)
        if dropped:
            log.warning("Dropped %d rows with invalid dates / missing IDs.", dropped)

        log.info("Loaded %d demand rows.", len(df))
        return df

    # ------------------------------------------------------------------
    # Core forecasting pipeline
    # ------------------------------------------------------------------
    def forecast_all_demands(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Iterate over all product×location combinations and produce forecasts.

        Returns
        -------
        forecasts_df : pd.DataFrame
            One row per future date per product×location.
        accuracy_df : pd.DataFrame
            MAE / RMSE / MAPE per product×location (long format).
        """
        if self.demand_df.empty:
            log.error("No demand data to process.  Returning empty DataFrames.")
            return pd.DataFrame(), pd.DataFrame()

        all_forecasts: list[pd.DataFrame] = []
        all_metrics: list[dict] = []

        combos = (
            self.demand_df[[self.cfg.product_col, self.cfg.location_col]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        total = len(combos)
        log.info("Forecasting %d product×location combinations …", total)

        for idx, row in combos.iterrows():
            pid = row[self.cfg.product_col]
            lid = row[self.cfg.location_col]
            label = f"P={pid} L={lid}"

            if (idx + 1) % 50 == 0 or idx == 0:
                log.info("  Progress: %d / %d  (%s)", idx + 1, total, label)

            ts = self._extract_time_series(pid, lid)
            if ts is None:
                all_metrics += self._null_metrics(pid, lid)
                continue

            train, val = self._train_val_split(ts)
            model, fit_ok = self._fit_prophet(train, label)
            if not fit_ok:
                all_metrics += self._null_metrics(pid, lid)
                continue

            # Validation accuracy
            metrics = self._validate(model, val, pid, lid, label)
            all_metrics += metrics

            # Future forecast
            forecast_df = self._forecast_future(model, pid, lid, label)
            if forecast_df is not None:
                all_forecasts.append(forecast_df)

        forecasts_df = (
            pd.concat(all_forecasts, ignore_index=True) if all_forecasts else pd.DataFrame()
        )
        accuracy_df = pd.DataFrame(all_metrics)
        log.info("Forecasting complete.  %d future rows produced.", len(forecasts_df))
        return forecasts_df, accuracy_df

    # ------------------------------------------------------------------
    # Helper methods (each does one thing)
    # ------------------------------------------------------------------
    def _extract_time_series(self, pid: str, lid: str) -> Optional[pd.DataFrame]:
        """Return sorted Prophet-format (ds, y) slice; None if insufficient rows."""
        mask = (
            (self.demand_df[self.cfg.product_col] == pid)
            & (self.demand_df[self.cfg.location_col] == lid)
        )
        ts = (
            self.demand_df[mask]
            .rename(columns={self.cfg.date_col: "ds", self.cfg.units_col: "y"})
            [["ds", "y"]]
            .copy()
        )
        ts["ds"] = pd.to_datetime(ts["ds"], errors="coerce")
        ts["y"] = pd.to_numeric(ts["y"], errors="coerce")
        ts.dropna(subset=["ds", "y"], inplace=True)
        ts.sort_values("ds", inplace=True)
        ts.reset_index(drop=True, inplace=True)

        if len(ts) < self.cfg.min_train_rows:
            log.warning(
                "Skipping %s / %s — only %d valid rows (need ≥%d).",
                pid, lid, len(ts), self.cfg.min_train_rows,
            )
            return None
        return ts

    def _train_val_split(self, ts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split *ts* into train and hold-out validation sets."""
        val_rows = min(self.cfg.validation_days, len(ts) // 4)
        if val_rows < 1:
            return ts.copy(), pd.DataFrame()
        return ts.iloc[:-val_rows].copy(), ts.iloc[-val_rows:].copy()

    def _fit_prophet(
        self, train: pd.DataFrame, label: str
    ) -> tuple[Optional[Prophet], bool]:
        """Fit a Prophet model on *train*; return (model, success_flag)."""
        if len(train) < self.cfg.min_train_rows:
            log.warning("Too little training data for %s after split.", label)
            return None, False

        model = Prophet(
            yearly_seasonality=self.cfg.yearly_seasonality,
            weekly_seasonality=self.cfg.weekly_seasonality,
            daily_seasonality=self.cfg.daily_seasonality,
        )
        try:
            model.fit(train)
            return model, True
        except Exception as exc:
            log.error("Prophet fit failed for %s: %s", label, exc)
            return None, False

    def _validate(
        self,
        model: Prophet,
        val: pd.DataFrame,
        pid: str,
        lid: str,
        label: str,
    ) -> list[dict]:
        """Produce hold-out accuracy metrics; returns list of metric dicts."""
        if val.empty or model is None:
            return self._null_metrics(pid, lid)

        future = model.make_future_dataframe(
            periods=len(val), include_history=False
        )
        future = future[future["ds"].isin(val["ds"])].copy()
        if future.empty:
            return self._null_metrics(pid, lid)

        pred = model.predict(future)
        actual = val.set_index("ds").reindex(pred["ds"])["y"].values
        predicted = pred["yhat"].values

        valid = ~np.isnan(actual)
        if valid.sum() < 2:
            log.warning("Insufficient aligned validation rows for %s.", label)
            return self._null_metrics(pid, lid)

        m = calculate_accuracy_metrics(actual[valid], predicted[valid])
        return [
            {"product_id": pid, "location_id": lid, "Metric": k, "Value": v}
            for k, v in m.items()
        ]

    def _forecast_future(
        self, model: Prophet, pid: str, lid: str, label: str
    ) -> Optional[pd.DataFrame]:
        """Generate forward forecast; clip to non-negative integers."""
        try:
            future = model.make_future_dataframe(
                periods=self.cfg.forecast_horizon_days, include_history=False
            )
            result = model.predict(future)
        except Exception as exc:
            log.error("Forecast prediction failed for %s: %s", label, exc)
            return None

        out = result[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        for col in ["yhat", "yhat_lower", "yhat_upper"]:
            out[col] = out[col].apply(lambda x: max(0, int(round(x))))

        out.rename(
            columns={"ds": "forecast_date", "yhat": "forecasted_units"}, inplace=True
        )
        out["product_id"] = pid
        out["location_id"] = lid
        return out

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_forecasts_and_metrics(
        self, forecasts_df: pd.DataFrame, accuracy_df: pd.DataFrame
    ) -> None:
        """Persist forecast and accuracy CSVs to ``config.output_path``."""
        if not forecasts_df.empty:
            path = os.path.join(self.cfg.output_path, "fact_demand_forecasts.csv")
            forecasts_df.to_csv(path, index=False)
            log.info("Forecasts saved → %s  (%d rows)", path, len(forecasts_df))
        else:
            log.warning("No forecasts to save.")

        if not accuracy_df.empty:
            path = os.path.join(self.cfg.output_path, "metrics_forecast_accuracy.csv")
            accuracy_df.to_csv(path, index=False)
            log.info("Accuracy metrics saved → %s  (%d rows)", path, len(accuracy_df))
        else:
            log.warning("No accuracy metrics to save.")

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _null_metrics(pid: str, lid: str) -> list[dict]:
        return [
            {"product_id": pid, "location_id": lid, "Metric": m, "Value": np.nan}
            for m in ("MAE", "RMSE", "MAPE")
        ]


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fc = DemandForecaster()
    forecasts, metrics = fc.forecast_all_demands()
    fc.save_forecasts_and_metrics(forecasts, metrics)

    print("\n── Sample Forecasts ─────────────────────")
    print(forecasts.head() if not forecasts.empty else "No forecasts generated.")
    print("\n── Sample Accuracy Metrics ──────────────")
    print(metrics.head() if not metrics.empty else "No metrics generated.")