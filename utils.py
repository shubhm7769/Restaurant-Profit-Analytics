"""
utils.py
Simple, easy-to-explain Python functions for the 3-CSV Restaurant Profit Project.
Auto-loads, cleans, merges (Pandas), calculates Profit, trains ML, and exports Excel.
No SQL or database is used.
"""

import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


# 1. Auto-load, clean & merge all 3 CSV files using Pandas
def load_clean_merge():
    sales = pd.read_csv("data/restaurant_sales.csv")
    costs = pd.read_csv("data/restaurant_costs.csv")
    channels = pd.read_csv("data/restaurant_channels.csv")

    raw_rows = {"sales": len(sales), "costs": len(costs), "channels": len(channels)}
    dups_removed = int(sales.duplicated().sum() + costs.duplicated().sum())

    # Clean all 3 tables: strip spaces, replace fake nulls, drop duplicates
    for df in (sales, costs, channels):
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip()
        df.replace(["N/A", "null", "nan", "None", ""], np.nan, inplace=True)

    sales = sales.drop_duplicates(subset=["Order_ID"]).reset_index(drop=True)
    costs = costs.drop_duplicates(subset=["Order_ID"]).reset_index(drop=True)
    channels = channels.drop_duplicates(subset=["Channel_ID"]).reset_index(drop=True)

    # Fix negative cost errors & fill missing values
    for col in ["Food_Cost", "Labor_Cost", "Packaging_Cost", "Delivery_Cost", "Marketing_Cost"]:
        costs[col] = costs[col].abs()

    sales["Rating"] = sales["Rating"].fillna(sales["Rating"].median())
    sales["Payment_Method"] = sales["Payment_Method"].fillna("Unknown")
    sales["Customer_Type"] = sales["Customer_Type"].fillna("Unknown")
    costs["Prep_Time_Min"] = costs["Prep_Time_Min"].fillna(costs["Prep_Time_Min"].median())

    # Parse Order_Date and extract Month
    sales["Order_Date"] = pd.to_datetime(sales["Order_Date"], errors="coerce")
    sales["Month"] = sales["Order_Date"].dt.to_period("M").astype(str)

    # Merge all 3 CSVs with Pandas (no SQL!)
    df = pd.merge(sales, costs.drop(columns=["Restaurant_Name"]), on="Order_ID", how="left")
    df = pd.merge(df, channels, on="Channel_ID", how="left")
    df["Channel"] = df["Channel_Name"]

    # Calculate Revenue, Cost, Profit & Profit Margin %
    df["Gross_Revenue"] = df["Quantity"] * df["Unit_Price"]
    df["Discount_Amount"] = df["Gross_Revenue"] * (df["Discount_Pct"] / 100)
    df["Net_Revenue"] = df["Gross_Revenue"] - df["Discount_Amount"]
    df["Commission_Fee"] = df["Net_Revenue"] * (df["Commission_Pct"] / 100) + df["Fixed_Platform_Fee"]
    df["Total_Cost"] = (
        df["Food_Cost"] + df["Labor_Cost"] + df["Packaging_Cost"]
        + df["Delivery_Cost"] + df["Marketing_Cost"] + df["Commission_Fee"]
    )
    df["Profit"] = df["Net_Revenue"] - df["Total_Cost"]
    df["Profit_Margin_%"] = np.where(df["Net_Revenue"] > 0, (df["Profit"] / df["Net_Revenue"]) * 100, 0.0)

    info = {"raw_rows": raw_rows, "clean_rows": len(df), "dups_removed": dups_removed}
    return df, info


# 2. Compute simple business insights from actual data
def get_insights(df, curr="$"):
    insights = []
    ch = df.groupby("Channel")["Profit_Margin_%"].mean().sort_values(ascending=False)
    if len(ch) >= 2:
        insights.append(
            f"**Best Channel:** `{ch.index[0]}` has the highest avg margin (**{ch.iloc[0]:.1f}%**), "
            f"while `{ch.index[-1]}` is lowest (**{ch.iloc[-1]:.1f}%**) — shift repeat buyers toward direct channels."
        )
    rest = df.groupby("Restaurant_Name")["Profit"].sum().sort_values(ascending=False)
    if len(rest) >= 2:
        insights.append(
            f"**Top Restaurant:** `{rest.index[0]}` earns the most profit (**{curr}{rest.iloc[0]:,.0f}**); "
            f"review food/labor costs and discounts at `{rest.index[-1]}` (**{curr}{rest.iloc[-1]:,.0f}**)."
        )
    loss_cnt = int((df["Profit"] < 0).sum())
    if loss_cnt > 0:
        insights.append(
            f"**Loss-Making Orders:** **{loss_cnt}** orders lost money — avoid heavy discounts on high-commission delivery orders."
        )
    return insights


# 3. Simple ML model to predict Profit (NO data leakage!)
def train_ml(df):
    # Exclude Revenue, Cost & Margin columns so the model does not cheat
    num_cols = ["Quantity", "Unit_Price", "Discount_Pct", "Commission_Pct", "Prep_Time_Min", "Rating"]
    cat_cols = ["Restaurant_Name", "Channel", "Category"]

    X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True)
    y = df["Profit"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    }

    rows = []
    best_name, best_model, best_r2, best_pred = "", None, -999.0, None
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        rows.append({"Model": name, "R² Score": round(r2, 4), "MAE (Avg Error)": round(mae, 2)})
        if r2 > best_r2:
            best_r2, best_name, best_model, best_pred = r2, name, model, pred

    # Feature importance from Random Forest (easy to show & explain in a chart)
    rf = models["Random Forest"]
    imp_df = (
        pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_})
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    return {
        "metrics": pd.DataFrame(rows),
        "best_name": best_name,
        "best_model": best_model,
        "feature_cols": list(X.columns),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "actual_vs_pred": pd.DataFrame({"Actual": y_test.values, "Predicted": best_pred}),
        "importance": imp_df,
    }


# 4. Simple future monthly profit forecast (Linear Regression on month number)
def forecast_next_months(df, months_ahead=3):
    ts = df.groupby("Month")["Profit"].sum().reset_index().sort_values("Month").reset_index(drop=True)
    ts["Month_Num"] = np.arange(len(ts))

    model = LinearRegression()
    model.fit(ts[["Month_Num"]], ts["Profit"])

    last_period = pd.Period(ts["Month"].iloc[-1], freq="M")
    future_rows = []
    for i in range(1, months_ahead + 1):
        num = len(ts) - 1 + i
        pred = float(model.predict(pd.DataFrame({"Month_Num": [num]}))[0])
        future_rows.append({"Month": str(last_period + i), "Profit": round(pred, 2), "Type": "Predicted"})

    actual = ts[["Month", "Profit"]].copy()
    actual["Type"] = "Actual"
    future = pd.DataFrame(future_rows)
    return pd.concat([actual, future], ignore_index=True), future


# 5. Export multi-sheet Excel report in memory
def make_excel(df, rest_df, ch_df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned Merged Data", index=False)
        rest_df.to_excel(writer, sheet_name="Restaurant Summary", index=False)
        ch_df.to_excel(writer, sheet_name="Channel Summary", index=False)
    return buf.getvalue()
