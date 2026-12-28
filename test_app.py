"""Quick test verifying all 3 CSVs load, clean, merge, train ML, and export Excel."""

from utils import forecast_next_months, get_insights, load_clean_merge, make_excel, train_ml


def test_project():
    df, info = load_clean_merge()
    assert len(df) == 2400
    assert info["dups_removed"] > 0
    assert df.isnull().sum().sum() == 0
    assert len(get_insights(df)) >= 2

    ml = train_ml(df)
    assert len(ml["metrics"]) == 2
    assert len(ml["importance"]) > 0
    assert "Net_Revenue" not in ml["feature_cols"]
    assert "Total_Cost" not in ml["feature_cols"]

    fc_all, fc_future = forecast_next_months(df, months_ahead=3)
    assert len(fc_future) == 3 and len(fc_all) > 10

    rest_df = df.groupby("Restaurant_Name")[["Net_Revenue", "Profit"]].sum().reset_index()
    ch_df = df.groupby("Channel")[["Net_Revenue", "Profit"]].sum().reset_index()
    assert len(make_excel(df.head(50), rest_df, ch_df)) > 1000
