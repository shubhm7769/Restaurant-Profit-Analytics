"""
app.py
Clean, simple Streamlit Dashboard for the 3-CSV Restaurant Profit Analytics Project.
Auto-loads: data/restaurant_sales.csv, data/restaurant_costs.csv, data/restaurant_channels.csv
Run: python -m streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import forecast_next_months, get_insights, load_clean_merge, make_excel, train_ml

st.set_page_config(page_title="Restaurant Profit Analytics", layout="wide")

# Clean, vibrant dashboard palette
TEAL = "#0D9488"
BLUE = "#2563EB"
GREEN = TEAL
AMBER = "#F59E0B"
RED = "#EF4444"
PURPLE = "#7C3AED"
PIE_COLORS = [TEAL, BLUE, AMBER, PURPLE, RED]

st.markdown(
    """
    <style>
      .kpi { background:#FFFFFF; padding:16px 18px; border-radius:12px; border:1px solid #CBD5E1; border-top:4px solid #0D9488; box-shadow:0 2px 6px rgba(15,23,42,0.06); }
      .kpi-lbl { font-size:11.5px; color:#475569; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; }
      .kpi-val { font-size:25px; color:#0F172A; font-weight:800; margin-top:4px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label, value, color=BLUE):
    st.markdown(
        f'<div class="kpi" style="border-top-color:{color}">'
        f'<div class="kpi-lbl">{label}</div><div class="kpi-val">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- AUTO-LOAD ALL 3 CSV FILES ----------
@st.cache_data
def get_data():
    return load_clean_merge()


df_all, info = get_data()

# ---------- SIDEBAR FILTERS ----------
st.sidebar.header("Restaurant Analytics")
st.sidebar.caption("Auto-loaded 3 local CSV files via Pandas")
curr = st.sidebar.selectbox("Currency", ["$", "₹", "€", "£"])

rest_list = sorted(df_all["Restaurant_Name"].unique())
ch_list = sorted(df_all["Channel"].unique())
sel_rest = st.sidebar.multiselect("Restaurant", rest_list, default=rest_list)
sel_ch = st.sidebar.multiselect("Channel", ch_list, default=ch_list)

df = df_all[df_all["Restaurant_Name"].isin(sel_rest) & df_all["Channel"].isin(sel_ch)]
st.sidebar.write("---")
st.sidebar.caption(f"Orders: {len(df):,} / {len(df_all):,} | Dups removed: {info['dups_removed']}")

# ---------- HEADER ----------
st.title("Restaurant Profit Analytics Dashboard")
st.caption("Sources: restaurant_sales.csv, restaurant_costs.csv, restaurant_channels.csv")

if df.empty:
    st.warning("Select at least one Restaurant and Channel.")
    st.stop()

# ---------- 3 SIMPLE TABS ----------
tab1, tab2, tab3 = st.tabs(["Dashboard", "Analysis & Insights", "ML & Downloads"])

rest_df = df.groupby("Restaurant_Name")[["Net_Revenue", "Total_Cost", "Profit"]].sum().reset_index()
rest_df["Margin %"] = (rest_df["Profit"] / rest_df["Net_Revenue"] * 100).round(1)

ch_df = df.groupby("Channel")[["Net_Revenue", "Commission_Fee", "Total_Cost", "Profit"]].sum().reset_index()
ch_df["Margin %"] = (ch_df["Profit"] / ch_df["Net_Revenue"] * 100).round(1)

# ==================== TAB 1: DASHBOARD ====================
with tab1:
    rev = df["Net_Revenue"].sum()
    cost = df["Total_Cost"].sum()
    profit = df["Profit"].sum()
    margin = (profit / rev * 100) if rev else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Net Revenue", f"{curr}{rev:,.0f}", BLUE)
    with c2: kpi_card("Total Cost", f"{curr}{cost:,.0f}", RED)
    with c3: kpi_card("Net Profit", f"{curr}{profit:,.0f}", GREEN)
    with c4: kpi_card("Profit Margin", f"{margin:.1f}%", AMBER)

    st.write("")

    col1, col2 = st.columns(2)
    with col1:
        fig_r = px.bar(rest_df, x="Restaurant_Name", y=["Net_Revenue", "Profit"], barmode="group",
                       title="Revenue & Profit by Restaurant", color_discrete_sequence=[BLUE, GREEN])
        st.plotly_chart(fig_r, width="stretch")
    with col2:
        fig_c = px.bar(ch_df, x="Channel", y=["Net_Revenue", "Profit", "Commission_Fee"], barmode="group",
                       title="Channel Comparison (Revenue, Profit & Commission)", color_discrete_sequence=[BLUE, GREEN, RED])
        st.plotly_chart(fig_c, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        ts = df.groupby("Month")[["Net_Revenue", "Profit"]].sum().reset_index().sort_values("Month")
        fig_m = px.line(ts, x="Month", y=["Net_Revenue", "Profit"], markers=True,
                        title="Monthly Revenue & Profit Trend", color_discrete_sequence=[BLUE, GREEN])
        st.plotly_chart(fig_m, width="stretch")
    with col4:
        cat_df = df.groupby("Category")["Net_Revenue"].sum().reset_index()
        fig_p = px.pie(cat_df, names="Category", values="Net_Revenue", hole=0.45,
                       title="Revenue Share by Food Category", color_discrete_sequence=PIE_COLORS)
        st.plotly_chart(fig_p, width="stretch")

# ==================== TAB 2: ANALYSIS & INSIGHTS ====================
with tab2:
    st.subheader("Business Insights & Profit Optimization Tips")
    for tip in get_insights(df, curr):
        st.write(f"- {tip}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Restaurant-Wise Summary**")
        st.dataframe(rest_df.round(2), width="stretch", hide_index=True)
    with c2:
        st.markdown("**Channel-Wise Summary**")
        st.dataframe(ch_df.round(2), width="stretch", hide_index=True)

    with st.expander("Preview Cleaned & Merged Dataset (First 50 Rows)"):
        st.dataframe(df.head(50), width="stretch", hide_index=True)

# ==================== TAB 3: ML & DOWNLOADS ====================
with tab3:
    st.subheader("1. Machine Learning Profit Prediction")
    st.caption("Compares Linear Regression vs Random Forest (80/20 split). Revenue, Cost & Margin are excluded to prevent data leakage.")

    if st.button("Train Profit Prediction Model", type="primary"):
        st.session_state["ml"] = train_ml(df_all)

    if "ml" in st.session_state:
        ml = st.session_state["ml"]
        st.success(f"Best Model: {ml['best_name']}")
        st.dataframe(ml["metrics"], width="stretch", hide_index=True)

        # Chart 1 & Chart 2: Model Comparison + Actual vs Predicted
        p1, p2 = st.columns(2)
        with p1:
            fig_cmp = px.bar(ml["metrics"], x="Model", y="R² Score", text_auto=".3f",
                             title="Model Accuracy Comparison (R² Score)", color_discrete_sequence=[BLUE])
            st.plotly_chart(fig_cmp, width="stretch")
        with p2:
            sample = ml["actual_vs_pred"].head(300)
            fig_avp = px.scatter(sample, x="Actual", y="Predicted", opacity=0.65,
                                 title=f"Actual vs Predicted Profit ({ml['best_name']})", color_discrete_sequence=[GREEN])
            lo, hi = float(sample["Actual"].min()), float(sample["Actual"].max())
            fig_avp.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal Line", line=dict(color=RED, dash="dash")))
            st.plotly_chart(fig_avp, width="stretch")

        # Chart 3 & Chart 4: Feature Importance + Future Monthly Profit Forecast
        p3, p4 = st.columns(2)
        with p3:
            imp = ml["importance"].sort_values("Importance")
            fig_imp = px.bar(imp, x="Importance", y="Feature", orientation="h",
                             title="Top Factors Affecting Profit (Feature Importance)", color_discrete_sequence=[BLUE])
            st.plotly_chart(fig_imp, width="stretch")
        with p4:
            months_ahead = st.slider("Forecast Months Ahead", 1, 6, 3)
            fc_all, fc_future = forecast_next_months(df, months_ahead=months_ahead)
            fig_fc = px.line(fc_all, x="Month", y="Profit", color="Type", markers=True,
                             title="Monthly Profit & Future Forecast",
                             color_discrete_map={"Actual": GREEN, "Predicted": AMBER})
            st.plotly_chart(fig_fc, width="stretch")

        st.markdown("**Predicted Future Monthly Profit**")
        st.dataframe(fc_future, width="stretch", hide_index=True)

        # Single-order prediction form
        st.markdown("**Predict Profit for a Sample Order**")
        vals = {}
        cols = st.columns(3)
        for i, col in enumerate(ml["num_cols"] + ml["cat_cols"]):
            with cols[i % 3]:
                if col in ml["num_cols"]:
                    vals[col] = st.number_input(col, value=float(df_all[col].median()))
                else:
                    vals[col] = st.selectbox(col, sorted(df_all[col].unique()))
        if st.button("Predict Profit"):
            row = pd.get_dummies(pd.DataFrame([vals]), columns=ml["cat_cols"], drop_first=False)
            row = row.reindex(columns=ml["feature_cols"], fill_value=0)
            pred = ml["best_model"].predict(row)[0]
            st.info(f"Estimated Profit: {curr}{pred:,.2f}")

    st.markdown("---")
    st.subheader("2. Download Reports")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Cleaned Data (.csv)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_restaurant_data.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download Excel Report (.xlsx)",
            data=make_excel(df, rest_df, ch_df),
            file_name="restaurant_profit_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
        )
