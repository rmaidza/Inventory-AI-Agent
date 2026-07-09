"""
Generates a synthetic but realistically-patterned dataset for a restaurant's
inventory: daily sales/usage per item over 9 months, plus current stock
snapshot and reorder parameters.

This is synthetic data (no real restaurant dataset was available), designed
to include realistic patterns on purpose: weekend spikes, a growing item,
a declining item, a seasonal item, and one item with an artificial recent
demand spike, so the forecasting model and agent have real signal to find.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

ITEMS = [
    {"item": "Chicken Breast", "category": "Meat", "base_demand": 45, "unit_cost": 3.20, "lead_time_days": 3},
    {"item": "Ground Beef", "category": "Meat", "base_demand": 38, "unit_cost": 4.10, "lead_time_days": 3},
    {"item": "Tomatoes", "category": "Produce", "base_demand": 60, "unit_cost": 1.10, "lead_time_days": 2},
    {"item": "Lettuce", "category": "Produce", "base_demand": 40, "unit_cost": 0.90, "lead_time_days": 2},
    {"item": "Onions", "category": "Produce", "base_demand": 35, "unit_cost": 0.60, "lead_time_days": 2},
    {"item": "Bell Peppers", "category": "Produce", "base_demand": 25, "unit_cost": 1.30, "lead_time_days": 2},
    {"item": "Milk", "category": "Dairy", "base_demand": 30, "unit_cost": 1.80, "lead_time_days": 2},
    {"item": "Cheese", "category": "Dairy", "base_demand": 28, "unit_cost": 3.50, "lead_time_days": 3},
    {"item": "Butter", "category": "Dairy", "base_demand": 15, "unit_cost": 2.90, "lead_time_days": 3},
    {"item": "Eggs", "category": "Dairy", "base_demand": 50, "unit_cost": 0.25, "lead_time_days": 2},
    {"item": "Flour", "category": "Dry Goods", "base_demand": 20, "unit_cost": 0.55, "lead_time_days": 5},
    {"item": "Rice", "category": "Dry Goods", "base_demand": 22, "unit_cost": 0.65, "lead_time_days": 5},
    {"item": "Pasta", "category": "Dry Goods", "base_demand": 24, "unit_cost": 0.80, "lead_time_days": 5},
    {"item": "Olive Oil", "category": "Dry Goods", "base_demand": 12, "unit_cost": 6.50, "lead_time_days": 5},
    {"item": "Coffee Beans", "category": "Beverages", "base_demand": 18, "unit_cost": 8.20, "lead_time_days": 4},
    {"item": "Soft Drinks", "category": "Beverages", "base_demand": 55, "unit_cost": 0.45, "lead_time_days": 3},
    {"item": "Pumpkin Puree", "category": "Seasonal", "base_demand": 5, "unit_cost": 2.20, "lead_time_days": 6},
    {"item": "Ice Cream", "category": "Frozen", "base_demand": 20, "unit_cost": 2.75, "lead_time_days": 4},
]

N_DAYS = 270
start_date = datetime(2025, 1, 1)
dates = [start_date + timedelta(days=i) for i in range(N_DAYS)]

rows = []
for item in ITEMS:
    name = item["item"]
    base = item["base_demand"]

    for i, date in enumerate(dates):
        day_of_week = date.weekday()  # 0=Mon ... 6=Sun
        weekend_multiplier = 1.35 if day_of_week in (4, 5) else (1.15 if day_of_week == 6 else 1.0)

        # Item-specific patterns
        if name == "Coffee Beans":
            # Growing item: steadily increasing popularity over the period
            trend_multiplier = 1.0 + (i / N_DAYS) * 0.6
        elif name == "Ice Cream":
            # Declining item: losing popularity over the period
            trend_multiplier = 1.3 - (i / N_DAYS) * 0.5
        elif name == "Pumpkin Puree":
            # Seasonal: sharp spike in Oct-Nov (days ~270-300), otherwise near-zero
            month = date.month
            trend_multiplier = 6.0 if month in (10, 11) else 0.3
        elif name == "Soft Drinks" and i > N_DAYS - 21:
            # Recent demand spike in the last 3 weeks (e.g. a promotion or heat wave)
            trend_multiplier = 1.8
        else:
            trend_multiplier = 1.0

        noise = np.random.normal(1.0, 0.15)
        demand = max(0, round(base * weekend_multiplier * trend_multiplier * noise))

        rows.append({"date": date.strftime("%Y-%m-%d"), "item": name, "category": item["category"], "units_sold": demand})

sales_df = pd.DataFrame(rows)
sales_df.to_csv("data/sales_transactions.csv", index=False)
print(f"Saved sales_transactions.csv: {sales_df.shape[0]} rows, {sales_df['item'].nunique()} items, {N_DAYS} days")

# Current inventory snapshot (as of the day after the last sales record)
stock_rows = []
for item in ITEMS:
    name = item["item"]
    recent_avg_daily = sales_df[sales_df["item"] == name].tail(14)["units_sold"].mean()
    reorder_threshold = round(recent_avg_daily * item["lead_time_days"] * 1.5)  # safety stock buffer
    # Randomize current stock relative to threshold so some items are already below it
    current_stock = round(reorder_threshold * np.random.uniform(0.4, 2.2))
    stock_rows.append({
        "item": name,
        "category": item["category"],
        "current_stock": current_stock,
        "reorder_threshold": reorder_threshold,
        "unit_cost": item["unit_cost"],
        "lead_time_days": item["lead_time_days"],
    })

stock_df = pd.DataFrame(stock_rows)
stock_df.to_csv("data/inventory_stock.csv", index=False)
print(f"Saved inventory_stock.csv: {stock_df.shape[0]} items")
print(stock_df)
