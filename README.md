# Predicting Electric Vehicle Charging Station Utilization
This project aims to use a regression model to forecast real-time charging station usage based on time, weather, cost, and location. We will identify primary demand drivers, evaluate model performance, and deliver actionable recommendations.
## 📌 Project Overview
This project aims to model and forecast real-time utilization of electric vehicle (EV) charging stations. Using a large-scale synthetic dataset, we apply various regression and machine learning techniques to identify key demand drivers—such as time of day, weather conditions, traffic congestion, and dynamic pricing—and provide actionable insights for network operators, urban planners, and EV drivers.

## 🎯 Objectives
- Predict EV charging station utilization across 150 stations in 15 U.S. metropolitan areas.
- Identify and quantify the impact of environmental, temporal, and operational factors on demand.
- Compare multiple machine learning models to determine the best approach for different use cases (system-wide planning vs. station-level operations).
- Provide a replicable analytical pipeline and visualizations for stakeholders.

## 👥 Team Members & Contributions
| Team Member       | Responsibilities                                                                 |
|-------------------|----------------------------------------------------------------------------------|
| Innocent Gumunyu  | Research planning, statistical analysis, data cleaning, modeling and EDA                 |
| Devdeepsinh Zala  | Python coding, data preprocessing, exploratory analysis                          |
| Madan Kumar       | EDA, time-series analysis, forecasting, XGBoost modeling, GitHub reproducibility |
| Eric Wang         | Feature engineering, machine learning model analysis, final report writing       |

## 📊 Dataset
- **Source:** Kaggle synthetic dataset: "EV Charging Station Availability (2025)"
- **Scale:** 1.3 million time-series records with 33 features
- **Scope:** 150 stations across 8 networks in 15 urban locations
- **Time Period:** 6 months (July – December 2025)
- **Features Include:** Station specifications, real-time availability, dynamic pricing, weather conditions, traffic data

## 🛠️ Methodology
We employed a collaborative approach where each team member implemented a unique machine learning model. All models were evaluated using cross-validation to ensure robustness and prevent data leakage.

### Models Evaluated:
1. **Linear Regression** – Baseline for interpretability
2. **Ridge Regression** – Addresses multicollinearity
3. **Random Forest** – Handles complex feature interactions
4. **XGBoost** – Gradient boosting for non-linear patterns

## 🔍 Key Findings from Exploratory Data Analysis (EDA)
- **Average utilization rate:** 0.43, with more than 50% of stations above the median
- **Peak usage:** Morning and evening commute hours
- **Weather impact:** Highest utilization during freezing or extremely hot weather
- **Top correlations:** Utilization vs. traffic congestion (0.44), utilization vs. hour of day (0.47)
- **Equity analysis:** Overall Gini = 0.133; highest inequality at night (Gini = 0.221)
- **Weekend vs. Weekday:** Weekdays show sharp commute peaks; weekends are flatter and midday-centered

## 📈 Model Performance Summary
| Model             | R² (Test) | MAPE     | RMSE    | Key Strength                                      |
|-------------------|-----------|----------|---------|---------------------------------------------------|
| Ridge Regression  | 0.986     | 11.23%   | 0.028   | Best generalization, handles multicollinearity    |
| Random Forest     | 0.974     | 3.09%    | 0.039   | Lowest MAPE, high reliability                     |
| XGBoost           | 0.962     | 12.32%   | 0.058   | Strong performance, scalable                      |
| Linear Regression | 0.31      | –        | –       | Baseline – failed to capture complexity           |

## 💡 Potential Applications
- **Network Operators:** Dynamic pricing, capacity planning, real-time dashboard for monitoring predicted utilization
- **Urban Planners:** Infrastructure equity assessment, future station placement
- **EV Drivers:** Integration into apps for wait time predictions and station recommendations

## ⚠️ Challenges & Limitations
- **Synthetic Data:** May not perfectly reflect real-world behaviors
- **Temporal Scope:** 6-month window lacks long-term yearly seasonality
- **Data Gaps:** No user demographics for equity analysis by income/race
- **Economic Variables:** Slowly changing variables like gas prices may be absorbed by temporal features
- **Multicollinearity:** Mitigated using Ridge Regression (L2 penalty)

## 🚀 Future Work
- Incorporate real-world city usage statistics and socioeconomic census data
- Deeper equity modeling and analysis
- Extend temporal scope to capture yearly trends
- Develop a real-time dashboard prototype for stakeholders
## Setup

> Requires [Homebrew](https://brew.sh) if on macOS.

```bash
git clone <url>
brew install python@3.12
pip install uv
cd <project-directory>
uv sync
```

## Working with Notebooks

Convert a paired `.md` file to a Jupyter notebook:

```bash
uv run jupytext --to ipynb *.md
```

Sync changes from a Jupyter notebook back to its paired `.md` file:

```bash
uv run jupytext --sync EDA.md
```
