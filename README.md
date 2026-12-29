# Restaurant Profit Analytics (3-CSV Auto-Load Project)

A **small, clean, beginner-friendly Data Analyst Internship Project** built with **Python, Pandas, NumPy, Plotly, Streamlit, and Scikit-learn** (no SQL or database).

## Files

```text
Unified project 1/
├── app.py                   # Streamlit dashboard (3 simple tabs)
├── utils.py                 # Auto-load, clean, merge 3 CSVs, insights, ML & Excel export
├── test_app.py              # Quick pytest check
├── requirements.txt         # Python dependencies
├── .streamlit/config.toml   # Clean light theme
└── data/
    ├── restaurant_sales.csv      # Orders, restaurants, items, revenue (auto-loaded)
    ├── restaurant_costs.csv      # Food, labor, packaging, delivery, marketing costs (auto-loaded)
    ├── restaurant_channels.csv   # Channel commissions & fees (auto-loaded)
    └── generate_sample_data.py   # Script that generated the 3 CSV files
```

## How to Run

```powershell
# 1. Run test
python -m pytest -v

# 2. Launch dashboard
python -m streamlit run app.py
```

Open **http://localhost:8501** — all **3 CSV datasets load, clean, and merge automatically** (no manual upload needed!).




# **RESTAURANT PROFIT ANALYTICS**

**README Content Guide**

**Project:** Predictive Modeling and Profit Optimization for Multi-Channel Restaurant Operations

This guide explains what the project does, its purpose, the main files, and how to run it.

## **1. Project Overview**

Restaurant Profit Analytics is a Python-based data analysis project that studies restaurant sales, operating costs, and sales channels.

It combines three CSV files, cleans and analyzes the data, calculates revenue and profit, and displays the results in an interactive Streamlit dashboard.

The project also includes machine-learning models to estimate order-level profit using historical demonstration data. The dashboard provides charts, business insights, and downloadable reports.

## **2. Main Purpose**

The main purpose is to help restaurant managers understand business performance and identify areas where profitability may be improved.

- Compare revenue, costs, profit, and profit margin.
- Analyze performance by restaurant branch, sales channel, and food category.
- Review monthly revenue and profit trends.
- Identify loss-making orders and high-cost channels.
- Estimate the profit of a new order using a trained regression model.
- Download cleaned data and summary reports.

## **3. Technology Used**

| Technology   | Purpose                                        |
| ------------ | ---------------------------------------------- |
| Python       | Main programming language.                     |
| Pandas       | Loads, cleans, merges, and analyzes CSV data.  |
| NumPy        | Supports numerical calculations.               |
| Plotly       | Creates interactive charts.                    |
| Streamlit    | Builds the web dashboard.                      |
| Scikit-learn | Trains and evaluates profit-prediction models. |

## **4. Dataset Files**

The project includes three CSV files inside the `data/` folder. They load automatically when the dashboard starts. Users do not need to upload them manually.

| CSV File                  | What It Contains                                                                |
| ------------------------- | ------------------------------------------------------------------------------- |
| `restaurant_sales.csv`    | Order dates, restaurant, item, quantity, price, discount, and sales details.    |
| `restaurant_costs.csv`    | Food, labour, packaging, delivery, marketing, and preparation costs for orders. |
| `restaurant_channels.csv` | Sales channel names, commission percentages, fees, and channel details.         |

## **5. Main Project Files and Their Work**

| File                           | What It Does                                                                                                                                                          |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app.py`                       | Runs the Streamlit dashboard. Contains the page layout, sidebar filters, KPI cards, tabs, and charts.                                                                 |
| `utils.py`                     | Contains the main Python logic: loads the CSV files, cleans and merges data, calculates financial results, generates insights, trains ML models, and creates reports. |
| `test_app.py`                  | Contains automated tests for important project functions.                                                                                                             |
| `requirements.txt`             | Lists the Python libraries needed to run the project.                                                                                                                 |
| `README.md`                    | Explains the project, its features, files, and run instructions.                                                                                                      |
| `data/generate_sample_data.py` | Generates the sample CSV datasets used by the demonstration project.                                                                                                  |
| `.streamlit/config.toml`       | Stores Streamlit theme and appearance settings.                                                                                                                       |

## **6. Dashboard Sections**

**Dashboard:** Shows Net Revenue, Total Cost, Net Profit, Profit Margin, and interactive charts.

**Analysis & Insights:** Shows restaurant-wise and channel-wise summaries, business insights, and a preview of cleaned data.

**ML & Downloads:** Trains and compares prediction models, shows profit predictions, and provides CSV/Excel downloads.

## **7. How to Run the Project**

Open the project folder in VS Code or Antigravity. Open the terminal in that folder and run:

```bash
pip install -r requirements.txt
```

After the required libraries are installed, start the Streamlit dashboard:

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal, commonly:

```plaintext
http://localhost:8501
```

Open that URL in a browser.

**Note:** Make sure all three CSV files are present in the `data/` folder before starting the app.

## **8. Important Notes**

- This project uses Python and CSV files. It does not use MySQL or another database.
- The included datasets are sample/demo data. Do not describe them as real restaurant company records.
- Machine-learning scores depend on the sample data and must be checked by running the final code.
- Only publish datasets that are permitted to be shared.

This is the concise README-level project description. Detailed code explanations, formulas, and interview preparation can be documented separately




## 📸 Project Screenshots

### 1. Restaurant Analytics Dashboard
The main dashboard displays important business KPIs, including Net Revenue, Total Cost, Net Profit, and Profit Margin. It also provides restaurant-wise and channel-wise performance comparisons.

![Restaurant Analytics Dashboard](screenshots/dashboard.png)

### 2. Business Insights & Profit Optimization
This section provides business insights, identifies the best-performing restaurant and sales channel, highlights loss-making orders, and presents restaurant-wise and channel-wise summaries.

![Business Insights](screenshots/business-insights.png)

### 3. Machine Learning Model Performance
The project compares Linear Regression and Random Forest models using R² Score and Mean Absolute Error (MAE). It also visualizes actual versus predicted profit.

![ML Model Performance](screenshots/ml-model-performance.png)

### 4. Feature Importance & Profit Forecasting
This section displays the important factors affecting profit and forecasts future monthly profit using the Random Forest model.

![Feature Importance and Forecast](screenshots/forecast-analysis.png)

---

## Key Project Features

- Interactive Streamlit dashboard.
- Restaurant-wise and channel-wise profit analysis.
- Revenue, cost, profit, and profit margin KPIs.
- Business insights and profit optimization recommendations.
- Machine Learning using Linear Regression and Random Forest.
- Actual vs Predicted Profit visualization.
- Feature importance analysis.
- Future monthly profit forecasting.
- CSV data processing using Pandas.

## Technologies Used

Python | Pandas | NumPy | Streamlit | Plotly | Scikit-learn | Machine Learning

## Project Objective

The objective of this project is to analyse restaurant sales, costs, and multiple sales channels to understand business profitability, identify loss-making areas, and support better business decisions through data analytics and machine learning.