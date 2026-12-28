"""
data/generate_sample_data.py
Generates 3 consistent, connected CSV datasets for Multi-Channel Restaurant Operations:
  1. data/restaurant_sales.csv     -> Order-level sales & revenue data (5 restaurants, 12 months)
  2. data/restaurant_costs.csv     -> Order-level food, labor, packaging, delivery & marketing costs
  3. data/restaurant_channels.csv  -> Channel master table with commission % & platform fees

Note: Synthetic demo data created strictly for analytics, ML evaluation & dashboard testing.
A few realistic data quality flaws (missing values, 'N/A', exact duplicates, extra spaces)
are included so the automatic Pandas cleaning pipeline can demonstrate real before/after fixes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_three_csvs(output_dir: str | Path = "data", n_orders: int = 2400, seed: int = 42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # ---- TABLE 3: restaurant_channels.csv ----
    channels_df = pd.DataFrame([
        {
            "Channel_ID": "CH-01",
            "Channel_Name": "Dine-In",
            "Commission_Pct": 0.0,
            "Fixed_Platform_Fee": 0.0,
            "Target_Margin_Pct": 35.0,
            "Description": "In-restaurant table service with full staff support",
        },
        {
            "Channel_ID": "CH-02",
            "Channel_Name": "Takeaway",
            "Commission_Pct": 0.0,
            "Fixed_Platform_Fee": 0.0,
            "Target_Margin_Pct": 38.0,
            "Description": "Customer pickup at restaurant counter",
        },
        {
            "Channel_ID": "CH-03",
            "Channel_Name": "Direct Online",
            "Commission_Pct": 3.0,
            "Fixed_Platform_Fee": 0.35,
            "Target_Margin_Pct": 28.0,
            "Description": "Orders placed directly via restaurant website/app",
        },
        {
            "Channel_ID": "CH-04",
            "Channel_Name": "Online Delivery",
            "Commission_Pct": 24.0,
            "Fixed_Platform_Fee": 0.75,
            "Target_Margin_Pct": 16.0,
            "Description": "Third-party food delivery aggregator platforms",
        },
    ])

    restaurants = [
        ("Spice Courtyard", "Downtown", 1.05, 0.30),
        ("Urban Bistro", "Midtown", 1.02, 0.28),
        ("Coastal Table", "Waterfront", 1.10, 0.32),
        ("Metro Kitchen", "Business District", 1.00, 0.29),
        ("Garden Grill", "Suburbs", 0.96, 0.27),
    ]
    rest_probs = [0.24, 0.22, 0.20, 0.19, 0.15]

    menu = [
        ("Grilled Salmon Bowl", "Main Course", 20.00, 0.32),
        ("Margherita Pizza", "Main Course", 14.50, 0.24),
        ("Truffle Chicken Pasta", "Main Course", 18.00, 0.28),
        ("Classic Smash Burger", "Main Course", 13.50, 0.29),
        ("Spicy Paneer Wrap", "Main Course", 11.50, 0.26),
        ("Crispy Calamari", "Appetizers", 10.50, 0.27),
        ("Garlic Parmesan Fries", "Appetizers", 6.50, 0.19),
        ("Loaded Nachos", "Appetizers", 9.50, 0.23),
        ("Craft Iced Tea", "Beverages", 4.50, 0.12),
        ("Cold Brew Coffee", "Beverages", 5.25, 0.14),
        ("Mango Lassi", "Beverages", 5.50, 0.17),
        ("Chocolate Lava Cake", "Desserts", 8.50, 0.21),
        ("Classic Cheesecake", "Desserts", 8.75, 0.22),
        ("Family Pizza Feast", "Combos", 33.00, 0.29),
        ("Burger & Shake Combo", "Combos", 16.50, 0.28),
    ]

    ch_ids = channels_df["Channel_ID"].tolist()
    ch_probs = [0.32, 0.20, 0.18, 0.30]
    payments = ["Credit Card", "UPI / Mobile Wallet", "Cash", "Debit Card"]
    cust_types = ["Returning", "New", "Loyalty Member"]

    start_date = pd.Timestamp("2026-01-01")
    hour_choices = np.arange(10, 23)
    hour_weights = np.array([0.03, 0.06, 0.13, 0.14, 0.09, 0.05, 0.04, 0.06, 0.11, 0.13, 0.09, 0.05, 0.02])
    hour_weights = hour_weights / hour_weights.sum()

    sales_rows = []
    cost_rows = []

    for i in range(n_orders):
        order_id = f"ORD-{10000 + i}"
        day_off = int(rng.integers(0, 360))
        hr = int(rng.choice(hour_choices, p=hour_weights))
        ts = start_date + pd.Timedelta(days=day_off, hours=hr, minutes=int(rng.integers(0, 60)))

        # Mild seasonal growth trend across the year
        season_mult = 1.0 + 0.022 * (ts.month - 1)
        rest_name, city, price_mult, base_cogs_offset = restaurants[int(rng.choice(len(restaurants), p=rest_probs))]
        ch_id = str(rng.choice(ch_ids, p=ch_probs))
        item, cat, base_price, item_cogs = menu[int(rng.integers(0, len(menu)))]
        qty = int(rng.choice([1, 2, 3, 4], p=[0.46, 0.31, 0.16, 0.07]))
        unit_price = round(base_price * price_mult * season_mult, 2)
        gross_rev = round(unit_price * qty, 2)

        if ch_id == "CH-01":  # Dine-In
            disc_pct = float(rng.choice([0, 5, 10], p=[0.70, 0.20, 0.10]))
            labor = round(float(rng.uniform(2.0, 3.6) * (0.6 + 0.4 * qty)), 2)
            pack = round(0.20 * qty, 2)
            deliv = 0.0
            mkt = round(float(rng.uniform(0.1, 0.5)), 2)
            prep = 16.0
        elif ch_id == "CH-02":  # Takeaway
            disc_pct = float(rng.choice([0, 5, 10], p=[0.65, 0.25, 0.10]))
            labor = round(float(rng.uniform(1.0, 1.8) * (0.7 + 0.3 * qty)), 2)
            pack = round(0.90 * qty, 2)
            deliv = 0.0
            mkt = round(float(rng.uniform(0.1, 0.4)), 2)
            prep = 12.0
        elif ch_id == "CH-03":  # Direct Online
            disc_pct = float(rng.choice([0, 5, 10, 15], p=[0.35, 0.30, 0.25, 0.10]))
            labor = round(float(rng.uniform(1.1, 2.0) * (0.7 + 0.3 * qty)), 2)
            pack = round(1.20 * qty, 2)
            deliv = round(float(rng.uniform(1.8, 3.0)), 2)
            mkt = round(float(rng.uniform(0.6, 1.4)), 2)
            prep = 18.5
        else:  # Online Delivery (CH-04)
            disc_pct = float(rng.choice([0, 10, 15, 20, 25], p=[0.18, 0.24, 0.26, 0.20, 0.12]))
            labor = round(float(rng.uniform(1.1, 2.1) * (0.7 + 0.3 * qty)), 2)
            pack = round(1.45 * qty, 2)
            deliv = round(float(rng.uniform(1.4, 2.6)), 2)
            mkt = round(float(rng.uniform(0.8, 1.8)), 2)
            prep = 22.0

        disc_amt = round(gross_rev * disc_pct / 100.0, 2)
        net_rev = round(gross_rev - disc_amt, 2)
        food_ratio = np.clip((item_cogs + base_cogs_offset) / 2.0 + rng.normal(0, 0.03), 0.10, 0.50)
        food_cost = round(gross_rev * food_ratio, 2)
        prep_time = round(max(6.0, float(prep + qty * 1.4 + rng.normal(0, 2.8))), 1)
        rating = round(float(np.clip(4.45 - 0.025 * max(prep_time - 18, 0) + rng.normal(0, 0.42), 1.5, 5.0)), 1)

        sales_rows.append({
            "Order_ID": order_id,
            "Order_Date": ts.strftime("%Y-%m-%d %H:%M"),
            "Restaurant_Name": rest_name,
            "City": city,
            "Channel_ID": ch_id,
            "Category": cat,
            "Item_Name": item,
            "Quantity": qty,
            "Unit_Price": unit_price,
            "Discount_Pct": disc_pct,
            "Gross_Revenue": gross_rev,
            "Discount_Amount": disc_amt,
            "Net_Revenue": net_rev,
            "Payment_Method": str(rng.choice(payments, p=[0.40, 0.32, 0.16, 0.12])),
            "Customer_Type": str(rng.choice(cust_types, p=[0.48, 0.30, 0.22])),
            "Rating": rating,
        })

        cost_rows.append({
            "Order_ID": order_id,
            "Restaurant_Name": rest_name,
            "Food_Cost": food_cost,
            "Labor_Cost": labor,
            "Packaging_Cost": pack,
            "Delivery_Cost": deliv,
            "Marketing_Cost": mkt,
            "Prep_Time_Min": prep_time,
        })

    sales_df = pd.DataFrame(sales_rows)
    costs_df = pd.DataFrame(cost_rows)

    # Inject small realistic imperfections for automatic cleaning demonstration
    n = len(sales_df)
    sales_df.loc[rng.choice(sales_df.index, min(65, n), replace=False), "Rating"] = np.nan
    sales_df.loc[rng.choice(sales_df.index, min(30, n), replace=False), "Payment_Method"] = "N/A"
    sales_df.loc[rng.choice(sales_df.index, min(20, n), replace=False), "Customer_Type"] = "null"
    space_idx = rng.choice(sales_df.index, min(25, n), replace=False)
    sales_df.loc[space_idx, "Restaurant_Name"] = " " + sales_df.loc[space_idx, "Restaurant_Name"] + " "
    sales_df = pd.concat([sales_df, sales_df.sample(n=min(25, n), random_state=seed)], ignore_index=True)

    costs_df.loc[rng.choice(costs_df.index, min(18, n), replace=False), "Prep_Time_Min"] = np.nan
    costs_df.loc[rng.choice(costs_df.index, min(10, n), replace=False), "Packaging_Cost"] = -costs_df["Packaging_Cost"].iloc[:1].abs().values[0]
    costs_df = pd.concat([costs_df, costs_df.sample(n=min(15, n), random_state=seed)], ignore_index=True)

    # Remove old combined demo files if present so folder stays clean
    for old_name in ("restaurant_orders.csv", "restaurant_orders.xlsx"):
        p = out / old_name
        if p.exists():
            p.unlink()

    sales_path = out / "restaurant_sales.csv"
    costs_path = out / "restaurant_costs.csv"
    channels_path = out / "restaurant_channels.csv"

    sales_df.to_csv(sales_path, index=False)
    costs_df.to_csv(costs_path, index=False)
    channels_df.to_csv(channels_path, index=False)
    return sales_path, costs_path, channels_path


if __name__ == "__main__":
    p1, p2, p3 = generate_three_csvs()
    print(f"Created 3 CSV datasets:\n  1. {p1}\n  2. {p2}\n  3. {p3}")
