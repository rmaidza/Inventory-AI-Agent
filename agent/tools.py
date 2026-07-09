"""
Core tool functions for the inventory/restock agent.

These are plain Python functions, independently testable without any LLM
involved, so the forecasting and business logic can be verified on their
own before wiring them into an agent.
"""

import pandas as pd
import numpy as np
import joblib
import os

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_sales_df = pd.read_csv(os.path.join(_DIR, "data", "sales_transactions.csv"), parse_dates=["date"])
_stock_df = pd.read_csv(os.path.join(_DIR, "data", "inventory_stock.csv"))
_model_bundle = joblib.load(os.path.join(_DIR, "forecasting", "demand_model.pkl"))
_model = _model_bundle["model"]
_feature_cols = _model_bundle["feature_cols"]
_item_dummy_cols = _model_bundle["item_dummy_cols"]
_known_items = _model_bundle["items"]


def _normalize_item_name(item: str) -> str | None:
    """Case-insensitive fuzzy match against known item names."""
    item_lower = item.strip().lower()
    for known in _known_items:
        if known.lower() == item_lower:
            return known
    for known in _known_items:
        if item_lower in known.lower() or known.lower() in item_lower:
            return known
    return None


def get_sales_history(item: str, days: int = 30) -> dict:
    """Return recent sales history and trend summary for a given item."""
    matched = _normalize_item_name(item)
    if matched is None:
        return {"error": f"Unknown item '{item}'. Known items: {_known_items}"}

    item_sales = _sales_df[_sales_df["item"] == matched].sort_values("date")
    recent = item_sales.tail(days)

    return {
        "item": matched,
        "days_requested": days,
        "total_units_sold": int(recent["units_sold"].sum()),
        "avg_daily_units": round(float(recent["units_sold"].mean()), 1),
        "min_daily_units": int(recent["units_sold"].min()),
        "max_daily_units": int(recent["units_sold"].max()),
        "trend_first_half_avg": round(float(recent.iloc[: len(recent) // 2]["units_sold"].mean()), 1),
        "trend_second_half_avg": round(float(recent.iloc[len(recent) // 2 :]["units_sold"].mean()), 1),
    }


def get_current_stock(item: str) -> dict:
    """Return current stock level and reorder threshold for a given item."""
    matched = _normalize_item_name(item)
    if matched is None:
        return {"error": f"Unknown item '{item}'. Known items: {_known_items}"}

    row = _stock_df[_stock_df["item"] == matched].iloc[0]
    return {
        "item": matched,
        "current_stock": int(row["current_stock"]),
        "reorder_threshold": int(row["reorder_threshold"]),
        "unit_cost": float(row["unit_cost"]),
        "lead_time_days": int(row["lead_time_days"]),
        "below_threshold": bool(row["current_stock"] < row["reorder_threshold"]),
    }


def forecast_demand(item: str, days_ahead: int = 7) -> dict:
    """
    Forecast total demand for the next `days_ahead` days for a given item,
    using the trained Random Forest model, recursively predicting one day
    at a time (each day's prediction feeds the next day's lag features).
    """
    matched = _normalize_item_name(item)
    if matched is None:
        return {"error": f"Unknown item '{item}'. Known items: {_known_items}"}

    history = _sales_df[_sales_df["item"] == matched].sort_values("date").copy()
    recent_values = history["units_sold"].tolist()
    last_date = history["date"].max()

    predictions = []
    values_buffer = recent_values.copy()

    for step in range(1, days_ahead + 1):
        forecast_date = last_date + pd.Timedelta(days=step)
        lag_1 = values_buffer[-1]
        lag_7 = values_buffer[-7] if len(values_buffer) >= 7 else np.mean(values_buffer)
        rolling_mean_7 = np.mean(values_buffer[-7:])
        rolling_mean_14 = np.mean(values_buffer[-14:]) if len(values_buffer) >= 14 else np.mean(values_buffer)

        feature_row = {
            "day_of_week": forecast_date.dayofweek,
            "month": forecast_date.month,
            "lag_1": lag_1,
            "lag_7": lag_7,
            "rolling_mean_7": rolling_mean_7,
            "rolling_mean_14": rolling_mean_14,
        }
        for col in _item_dummy_cols:
            feature_row[col] = (col == f"item_{matched}")

        X = pd.DataFrame([feature_row])[_feature_cols + _item_dummy_cols]
        pred = max(0, _model.predict(X)[0])
        predictions.append(round(float(pred), 1))
        values_buffer.append(pred)

    return {
        "item": matched,
        "days_ahead": days_ahead,
        "daily_forecast": predictions,
        "total_forecast": round(sum(predictions), 1),
    }


def check_restock_needed(item: str) -> dict:
    """
    Combine current stock with forecasted demand over the item's supplier
    lead time to recommend whether (and how much) to reorder.
    """
    stock_info = get_current_stock(item)
    if "error" in stock_info:
        return stock_info

    lead_time = stock_info["lead_time_days"]
    forecast = forecast_demand(item, days_ahead=lead_time)
    expected_demand_during_lead_time = forecast["total_forecast"]

    projected_stock_at_delivery = stock_info["current_stock"] - expected_demand_during_lead_time
    needs_restock = projected_stock_at_delivery < 0 or stock_info["below_threshold"]

    recommended_order_qty = 0
    if needs_restock:
        # Order enough to cover the shortfall plus one more lead-time's worth as buffer
        shortfall = max(0, -projected_stock_at_delivery)
        recommended_order_qty = round(shortfall + expected_demand_during_lead_time)

    return {
        "item": stock_info["item"],
        "current_stock": stock_info["current_stock"],
        "reorder_threshold": stock_info["reorder_threshold"],
        "lead_time_days": lead_time,
        "forecasted_demand_during_lead_time": expected_demand_during_lead_time,
        "projected_stock_at_delivery": round(projected_stock_at_delivery, 1),
        "needs_restock": needs_restock,
        "recommended_order_qty": recommended_order_qty,
    }


def list_items_needing_restock() -> list:
    """Scan all items and return those that need restocking now."""
    results = []
    for item in _known_items:
        check = check_restock_needed(item)
        if check.get("needs_restock"):
            results.append(check)
    return sorted(results, key=lambda x: x["recommended_order_qty"], reverse=True)


def flag_demand_anomalies(z_threshold: float = 2.0) -> list:
    """
    Flag items whose most recent 7-day average demand deviates sharply
    (beyond z_threshold standard deviations) from a baseline period from
    14-60 days ago, a simple statistical anomaly check rather than a
    modeled one. The baseline deliberately excludes the most recent two
    weeks so a genuine recent shift isn't diluted by its own tail.
    """
    anomalies = []
    for item in _known_items:
        history = _sales_df[_sales_df["item"] == item].sort_values("date")
        if len(history) < 60:
            continue
        baseline = history.iloc[-60:-14]["units_sold"]
        recent = history.tail(7)["units_sold"]

        if baseline.std() == 0:
            continue

        z = (recent.mean() - baseline.mean()) / baseline.std()
        if abs(z) >= z_threshold:
            anomalies.append({
                "item": item,
                "recent_7day_avg": round(float(recent.mean()), 1),
                "baseline_avg": round(float(baseline.mean()), 1),
                "z_score": round(float(z), 2),
                "direction": "spike" if z > 0 else "drop",
            })
    return sorted(anomalies, key=lambda x: abs(x["z_score"]), reverse=True)
