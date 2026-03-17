# Predicting Electric Vehicle Charging Station Utilization

This project models and forecasts real-time EV charging station utilization using regression and machine learning techniques. Every modeling decision was directly informed by EDA findings, from feature engineering choices to model selection, to ensure the analytical pipeline is both statistically sound and practically actionable.

---

## 📌 Project Overview

Using a large-scale synthetic dataset of 1.3 million time-series records from 150 stations across 15 U.S. metropolitan areas, we identify the key drivers of charging demand — time of day, traffic congestion, weather, and dynamic pricing — and build predictive models that serve two distinct use cases: system-wide capacity planning and individual station operational decisions.

---

## 🎯 Objectives

- Predict EV charging station utilization across 150 stations in 15 U.S. metropolitan areas
- Identify and quantify the impact of environmental, temporal, and operational factors on demand
- Connect EDA findings directly to feature engineering and model selection decisions
- Compare models across two prediction levels — aggregate network and individual station
- Provide a replicable analytical pipeline and visualizations accessible to both technical and non-technical stakeholders

---

## 👥 Team Members & Contributions

| Team Member       | Responsibilities                                                                 |
|-------------------|----------------------------------------------------------------------------------|
| Innocent Gumunyu  | Research planning, statistical analysis, data cleaning, modeling and EDA         |
| Devdeepsinh Zala  | Python coding, data preprocessing, exploratory analysis, Ridge Regression        |
| Madan Kumar       | EDA, time-series analysis, forecasting, XGBoost modeling, GitHub reproducibility |
| Eric Wang         | Feature engineering, Random Forest modeling, final report writing                |

---

## 📊 Dataset

- **Source:** Kaggle synthetic dataset: "EV Charging Station Availability (2025)"
- **Scale:** 1,317,750 time-series records with 33 features
- **Scope:** 150 stations across 8 charging networks in 15 U.S. urban locations
- **Time Period:** 6 months (July – December 2025), recorded at 30-minute intervals
- **Features Include:** Station specifications, real-time availability, dynamic pricing, weather conditions, traffic congestion index, location type, charger type, and station status

---

## 🔍 Key EDA Findings & Their Modeling Implications

EDA was the foundation of every modeling decision in this project. The findings below each directly informed a specific feature engineering or model selection choice.

**1. Non-Normal Target Distribution**
Utilization rate follows a bimodal distribution — a spike near zero (mostly idle stations) and a spike near 1.0 (near-full stations). Formally confirmed by Kolmogorov-Smirnov (stat=0.1084, p=0.000) and Shapiro-Wilk (stat=0.9285, p=0.000) tests. This ruled out standard OLS whose residual normality assumptions are violated, and directly motivated tree-based models (Random Forest, XGBoost).

**2. Hour of Day is the Dominant Predictor**
Hour of day (r=0.473) emerged as the strongest predictor of utilization, stronger than any physical or economic variable. Utilization rises sharply from a trough at 4–5 AM to morning and evening peaks, following a non-linear curve that a straight line cannot capture. This motivated cyclical sin/cos encoding of hour (so that hour 23 and hour 0 are treated as adjacent, not 23 units apart) rather than using raw numeric hour as a feature.

**3. Traffic Congestion is the Strongest Non-Temporal Predictor**
Traffic congestion index (r=0.436) is the second strongest predictor. Congested roads correlate with higher charging demand — more cars on the road means more EV drivers stopping to charge. However, an endogeneity concern exists: busy periods drive both congestion and charging demand simultaneously. Lagged congestion features and the hour×congestion interaction term were included to partially address this.

**4. Moderate Multicollinearity Between Key Features**
VIF analysis revealed temperature_f (VIF=6.41) and traffic_congestion_index (VIF=6.02) in the moderate multicollinearity zone (5–10 threshold). Plain OLS would produce unstable coefficients for these features. This directly motivated Ridge regression (L2 regularization shrinks correlated coefficients) as the linear model and interaction terms (price×congestion, hour×congestion, temperature×precipitation) in XGBoost to capture combined effects without compounding raw collinearity.

**5. Individual Stations Have Persistent Behavioral Profiles**
Time series plots of 6 deliberately selected stations (2 high-utilization, 2 low-utilization, 2 high-volatility) showed that stations maintain consistent behavioral profiles over 6 months. High-utilization stations (e.g. EVgo San Francisco #4, mean=0.647) remain consistently busy; low-utilization stations (e.g. ChargePoint Atlanta #9, mean=0.228) remain consistently quiet; volatile stations swing regularly between near-0 and near-1 utilization. This persistence meant that a station's recent history is a strong predictor of its near-future behavior — directly motivating lag features (util_lag_1h, util_lag_24h, util_lag_168h) and a leakage-free station baseline feature in XGBoost.

**6. Equity Analysis — Lorenz Curve and Gini Coefficient**
Overall station utilization is relatively equal (Gini=0.133), meaning no small cluster of stations monopolizes demand. However, night-period inequality is highest (Gini=0.221), meaning overnight demand concentrates heavily in a few stations while most sit idle. Portland (0.111) and Atlanta (0.110) show the most within-city inequality. EVgo (0.157) and Shell Recharge (0.151) show the most unequal utilization within their fleets. These findings motivated the station baseline feature and flag that a single global model may underperform specifically during off-peak hours.

**7. Weekday vs Weekend Patterns**
Weekdays follow sharp, narrow commute-driven peaks (morning and evening). Weekends show a flatter, midday-centered curve more consistent with leisure travel. This confirmed day-type as a meaningful binary feature rather than simply including raw day-of-week as a numeric variable.

**8. Weather Drives Counterintuitive Demand**
Highest utilization occurs during freezing and extreme heat conditions — not mild weather. EV battery range degrades in temperature extremes, forcing more frequent and anxiety-driven charging stops. Heavy rain suppresses utilization by reducing overall driving activity. Raw temperature correlation (r=-0.025) is near zero because the positive effect of freezing and the negative effect of heavy rain partially cancel each other out in a linear calculation — confirming that weather's true signal is categorical, not linear.

---

## 🛠️ Methodology

### Data Preparation
Raw data (1.3M rows, one row per station per 30-minute timestamp) was cleaned, missing values imputed (median for numerical, mode for categorical), duplicates removed, and time-based features engineered including hour, day of week, month, weekend flag, time period bins, and weather categories.

### Two-Level Prediction Approach
A key methodological decision was recognizing that different stakeholders need different prediction granularities. We implemented two distinct approaches:

**Aggregate-level modeling (Ridge Regression, Random Forest):** 150 individual station records were aggregated into one mean utilization value per 30-minute timestamp (8,785 rows). This produces smooth, system-wide demand forecasts suitable for capacity planning. A chronological train/validation/test split was used (July–October train, November validation, December test) with TimeSeriesSplit cross-validation to prevent temporal leakage.

**Station-level modeling (XGBoost):** All 1.3 million rows were used, predicting each station's individual utilization. This is a harder problem — more noise, more behavioral heterogeneity — but more operationally useful. A random 80/20 train/test split was used with a leakage-free station baseline computed from training data only.

### EDA-Driven Feature Engineering (XGBoost)
Every feature in the XGBoost pipeline was motivated by a specific EDA finding:

| Feature | EDA Motivation |
|---------|---------------|
| hour_sin, hour_cos | Hour is top predictor (r=0.473); cyclical encoding preserves time adjacency |
| dow_sin, dow_cos, month_sin, month_cos | Weekday/weekend patterns and seasonal variation confirmed |
| is_peak_hour | Sharp utilization spikes at morning and evening peaks confirmed |
| util_lag_1h, util_lag_24h, util_lag_168h | Station time series showed strong behavioral autocorrelation |
| util_rolling_6h, util_rolling_24h | Recent demand trend per station is predictive |
| station_baseline | Gini/time series confirmed persistent station behavioral profiles |
| price×congestion, hour×congestion | VIF showed moderate multicollinearity between these pairs |
| temperature×precipitation | Combined weather severity signal |

---

## 📈 Model Performance

### Aggregate Network-Level Models
*(150 stations → 1 mean utilization per timestamp. Predicts system-wide demand.)*

| Model            | R² (Test) | MAPE (Test) | RMSE (Test) | Key Strength |
|------------------|-----------|-------------|-------------|--------------|
| Ridge Regression | 0.986     | 11.23%      | 0.028       | Handles multicollinearity via L2 regularization; best R² |
| Random Forest    | 0.974     | 3.09%       | 0.039       | Lowest MAPE; best proportional accuracy |
| Linear Regression| 0.314     | —           | 0.248       | Baseline; failed to capture non-linear patterns |

### Station-Level Model
*(All 1.3M rows. Predicts individual station utilization. Harder problem.)*

| Model   | R² (Test) | RMSE (Test) | MAE (Test) | Key Strength |
|---------|-----------|-------------|------------|--------------|
| XGBoost | 0.962     | 0.058       | 0.042      | Station-specific predictions; operationally actionable |

> **Note:** Ridge/Random Forest and XGBoost are not directly comparable. They solve different problems at different granularities. Ridge's higher R² reflects the easier task of predicting smooth network averages. XGBoost's 96.2% R² on raw station-level data with 4.2 percentage point average error is the more operationally significant result.

---

## 💡 Potential Applications

- **Network Operators:** Dynamic pricing and capacity planning driven by 96% accurate station-level utilization forecasts
- **Urban Planners:** Gini analysis identified Portland and Atlanta as highest-inequality cities, directly informing where new infrastructure investment is needed most
- **EV Drivers:** Model predictions precise to 4.2 percentage points enable real-time app integration for wait time estimation and optimal station routing
- **Real-Time Dashboard:** Operators can monitor predicted vs actual utilization per station and trigger pricing or status adjustments before congestion occurs

---

## ⚠️ Challenges & Limitations

- **Synthetic Data:** May not perfectly reflect real-world behaviors; 96% R² should be treated as an upper bound rather than a real-world expectation
- **Temporal Scope:** 6-month window lacks long-term yearly seasonality
- **Cold Start Problem:** Lag features rely on recent station history; brand new stations with no history would fall back to station baseline mean, reducing prediction precision
- **Data Gaps:** No user demographics for equity analysis by income or race group
- **Economic Variables:** Slowly changing variables like gas prices may be absorbed by temporal features during model training
- **Multicollinearity:** Moderate multicollinearity between temperature (VIF=6.41) and congestion (VIF=6.02) mitigated using Ridge L2 regularization and interaction terms

---

## 🚀 Future Work

- Incorporate real-world city usage statistics from open data portals
- Integrate socioeconomic census tract data to enable income-level equity modeling
- Extend temporal scope to capture yearly seasonal trends
- Separate peak vs off-peak model evaluation given night-period Gini inequality finding
- Develop a real-time dashboard prototype for network operators
- Test LSTM or temporal fusion transformer models for longer-horizon forecasting

---

## 🗂️ Repository Structure
```
├── DSCI_521_Project.ipynb       # Main project notebook (data cleaning, EDA, regression models)
├── EDA.ipynb                    # Extended EDA (time series, Lorenz/Gini, VIF, normality tests)
├── ridge_regression.ipynb       # Ridge Regression — aggregate network-level forecasting
├── random_forest.ipynb          # Random Forest — aggregate network-level forecasting
├── xgboost_model.ipynb          # XGBoost — individual station-level prediction
├── README.md                    # Project overview, methodology, and results
├── pyproject.toml               # Project dependencies and environment setup
├── uv.lock                      # Locked dependency versions for reproducibility
├── .gitignore                   # Git ignore rules
└── .python-version              # Python version specification
```
---

## ⚙️ Setup

> Requires [Homebrew](https://brew.sh) if on macOS.

```bash
git clone <url>
brew install python@3.12
pip install uv
cd <project-directory>
uv sync
```

### Working with Notebooks

Convert a paired `.md` file to a Jupyter notebook:

```bash
uv run jupytext --to ipynb *.md
```

Sync changes from a Jupyter notebook back to its paired `.md` file:

```bash
uv run jupytext --sync EDA.md
```
