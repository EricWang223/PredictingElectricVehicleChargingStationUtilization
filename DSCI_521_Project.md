---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
kernelspec:
  name: python3
  display_name: Python 3 (ipykernel)
  language: python
---

+++ {"id": "t_9F_OUIeoNz"}

Mounting google drive

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
id: EQRzWp6bgYut
outputId: e57370c2-2365-4b64-fa04-d6b42baf272e
---
from google.colab import drive
drive.mount('/content/drive')
```

+++ {"id": "ueKz-sbse3yc"}

Importing the data and viewing the first 5 rows

```{code-cell} ipython3
:id: bA41A-gajHwD

import pandas as pd
import numpy as np
path = '/content/drive/MyDrive/original data/ev_charging_station_data.csv'
df = pd.read_csv(path)
```

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
  height: 429
id: J_AB5NgylMIe
outputId: a00c4eae-1cfc-4368-ffac-06ee369bbb44
---
df.head(5)
```

+++ {"id": "4J6TwqCSfQxc"}

Importing modules to clean and transform the data as well as compute EDA visuals.

```{code-cell} ipython3
:id: UCwv-efPobOh

import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
```

```{code-cell} ipython3
:id: S07ZRjHnAnUj

# Setting plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
```

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
id: phEtR9CzArrj
outputId: 00db860e-a550-4d6a-b9b3-9c48d8f07d39
---
# Setting display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("Libraries imported successfully!")
```

+++ {"id": "1j6e7NaHffXH"}

Creating a user defined function  to clean and process the data so that the data becaome consistent, formated, free of error to obtain accurate results when making some computations.

```{code-cell} ipython3
:id: YECUEVFJA7W7

def clean_and_preprocess_data(df):
    """
    Comprehensive data cleaning and preprocessing function
    """
    print("\n" + "="*50)
    print("STARTING DATA CLEANING AND PREPROCESSING")
    print("="*50)

    # Creating a copy to avoid modifying original data
    df_clean = df.copy()

    # 1. Converting timestamp to datetime
    df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'])

    # 2. Checking for missing values
    print("\n📊 Missing values by column:")
    missing_values = df_clean.isnull().sum()
    missing_pct = (missing_values / len(df_clean)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_values,
        'Missing Percentage': missing_pct
    })
    print(missing_df[missing_values > 0])

    # 3. Handling missing values
    print("\n🔧 Handling missing values...")

    # Filling in with median for unkown numerical columns,
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"  - Filled {col} with median: {median_val:.4f}")

    # Fillin in null values with mode on on categorical variables,
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0 and col != 'timestamp':
            mode_val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(mode_val)
            print(f"  - Filled {col} with mode: {mode_val}")

    # 4. Checking for duplicates
    duplicates = df_clean.duplicated().sum()
    print(f"\n📋 Duplicate rows: {duplicates}")
    if duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"  - Removed {duplicates} duplicates")

    # 5. Creating time-based features
    print("\n⏰ Creating time-based features...")
    df_clean['hour'] = df_clean['timestamp'].dt.hour
    df_clean['day'] = df_clean['timestamp'].dt.day
    df_clean['day_of_week'] = df_clean['timestamp'].dt.dayofweek
    df_clean['month'] = df_clean['timestamp'].dt.month
    df_clean['year'] = df_clean['timestamp'].dt.year
    df_clean['weekend'] = df_clean['day_of_week'].isin([5, 6]).astype(int)

    # Creating time period categories
    def get_time_period(hour):
        if 5 <= hour < 9:
            return 'Morning Peak (5-9)'
        elif 9 <= hour < 16:
            return 'Midday (9-16)'
        elif 16 <= hour < 20:
            return 'Evening Peak (16-20)'
        else:
            return 'Night (20-5)'

    df_clean['time_period'] = df_clean['hour'].apply(get_time_period)

    # 6. Creating weather categories
    def categorize_weather(temp, condition):
        if 'extreme_heat' in condition or temp > 95:
            return 'Extreme Heat'
        elif 'freezing' in condition or temp < 32:
            return 'Freezing'
        elif 'rain' in condition:
            return 'Rainy'
        elif 'snow' in condition:
            return 'Snowy'
        elif 'cloud' in condition:
            return 'Cloudy'
        else:
            return 'Clear'

    df_clean['weather_category'] = df_clean.apply(
        lambda row: categorize_weather(row['temperature_f'], row['weather_condition']),
        axis=1
    )

    # 7. Calculating utilization rate (if not already 0-1 scale)
    if df_clean['utilization_rate'].max() > 1:
        df_clean['utilization_rate'] = df_clean['utilization_rate'] / 100

    # 8. Creating congestion categories
    df_clean['congestion_level'] = pd.cut(
        df_clean['traffic_congestion_index'],
        bins=[0, 3, 6, 10],
        labels=['Low', 'Medium', 'High']
    )

    # 9. Bulding price analysis features
    df_clean['price_per_kwh'] = df_clean['current_price']

    # 10. Creating Station status flags
    df_clean['is_operational'] = (df_clean['station_status'] == 'operational').astype(int)
    df_clean['has_wait_time'] = (df_clean['estimated_wait_time_mins'] > 0).astype(int)

    print("\n✅ Data cleaning and preprocessing complete!")
    print(f"Final dataset shape: {df_clean.shape}")

    return df_clean
```

+++ {"id": "cuwKJQ7ZhzMf"}

Cleaning the data as per the specifications in the user defined function as well as creating a new dataframe of clean data that is to be used on all computatios to avoid bias and and other computational errors associated with unclean data.

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
id: MdBNZGsSh0JD
outputId: 7da87b96-8022-44ec-8ee0-ec20ff1db4ff
---
df_cleaned = clean_and_preprocess_data(df)

print("\n" + "="*50)
print("DATA OVERVIEW AFTER CLEANING")
print("="*50)
print(f"\nDataset info:")
print(f"Total records: {len(df_cleaned):,}")
print(f"Total stations: {df_cleaned['station_id'].nunique()}")
print(f"Total cities: {df_cleaned['city'].nunique()}")
print(f"Date range: {df_cleaned['timestamp'].min()} to {df_cleaned['timestamp'].max()}")
print(f"\nColumn types:")
print(df_cleaned.dtypes.value_counts())

# Saving cleaned data
df_cleaned.to_csv('/content/drive/MyDrive/original data/ev_charging_station_data_cleaned.csv', index=False)
print("\n💾 Cleaned data saved to Google Drive")
```

+++ {"id": "oBR4vcxpjVVJ"}

Performing explaratory data analysis on the cleaned data set to gain insights into the data. A user defined function perform_eda was used to create a set of plots and tables that describes the data and certain attributes of interest.

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
  height: 1000
id: 5h4AGzYojWeC
outputId: 5cd71093-13b5-4486-9614-f888beee11e6
---
def perform_eda(df):
    """
    Comprehensive Exploratory Data Analysis
    """
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)

    # Setting up the plotting style
    sns.set_style("whitegrid")
    sns.set_palette("husl")

    # 1. Descriptive Statistics
    print("\n📊 DESCRIPTIVE STATISTICS")
    print("-" * 30)
    print("\nNumerical features summary:")
    numeric_stats = df.describe()
    print(numeric_stats)

    print("\n" + "="*50)
    print("VISUALIZATIONS")
    print("="*50)

    # Creating a figure with multiple subplots
    fig = plt.figure(figsize=(20, 24))

    # 2. Distribution of Utilization Rate
    ax1 = plt.subplot(5, 3, 1)
    sns.histplot(df['utilization_rate'], bins=50, kde=True)
    plt.title('Distribution of Utilization Rate', fontsize=14, fontweight='bold')
    plt.xlabel('Utilization Rate')
    plt.ylabel('Frequency')

    # 3. Box plot of Utilization Rate
    ax2 = plt.subplot(5, 3, 2)
    sns.boxplot(y=df['utilization_rate'])
    plt.title('Box Plot of Utilization Rate', fontsize=14, fontweight='bold')
    plt.ylabel('Utilization Rate')

    # 4. Utilization by Hour of Day
    ax3 = plt.subplot(5, 3, 3)
    hourly_avg = df.groupby('hour')['utilization_rate'].mean()
    plt.plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2, markersize=8)
    plt.axvspan(7, 9, alpha=0.3, color='green', label='Morning Peak (7-9 AM)')
    plt.axvspan(17, 20, alpha=0.3, color='orange', label='Evening Peak (5-8 PM)')
    plt.title('Average Utilization by Hour of Day', fontsize=14, fontweight='bold')
    plt.xlabel('Hour of Day (0-23)')
    plt.ylabel('Average Utilization Rate')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 5. Utilization by Weather Condition
    ax4 = plt.subplot(5, 3, 4)
    weather_order = ['Clear', 'Partly Cloudy', 'Cloudy', 'Rainy', 'Extreme Heat', 'Freezing']
    weather_avg = df.groupby('weather_category')['utilization_rate'].mean().reindex(weather_order)
    colors = ['skyblue', 'lightgray', 'gray', 'blue', 'red', 'lightblue']
    weather_avg.plot(kind='bar', color=colors)
    plt.title('Average Utilization by Weather Condition', fontsize=14, fontweight='bold')
    plt.xlabel('Weather Condition')
    plt.ylabel('Average Utilization Rate')
    plt.xticks(rotation=45)

    # 6. Utilization by Station Status
    ax5 = plt.subplot(5, 3, 5)
    status_avg = df.groupby('station_status')['utilization_rate'].mean().sort_values(ascending=False)
    status_avg.plot(kind='bar', color='coral')
    plt.title('Average Utilization by Station Status', fontsize=14, fontweight='bold')
    plt.xlabel('Station Status')
    plt.ylabel('Average Utilization Rate')
    plt.xticks(rotation=45)

    # 7. Utilization by Charger Type
    ax6 = plt.subplot(5, 3, 6)
    charger_avg = df.groupby('charger_type')['utilization_rate'].mean().sort_values(ascending=False)
    charger_avg.plot(kind='bar', color='green')
    plt.title('Average Utilization by Charger Type', fontsize=14, fontweight='bold')
    plt.xlabel('Charger Type')
    plt.ylabel('Average Utilization Rate')
    plt.xticks(rotation=45)

    # 8. Top 10 Stations by Utilization
    ax7 = plt.subplot(5, 3, 7)
    station_avg = df.groupby('station_name')['utilization_rate'].mean().sort_values(ascending=False).head(10)
    station_avg.plot(kind='barh', color='purple')
    plt.title('Top 10 Stations by Average Utilization', fontsize=14, fontweight='bold')
    plt.xlabel('Average Utilization Rate')
    plt.ylabel('Station Name')

    # 9. Bottom 10 Stations by Utilization
    ax8 = plt.subplot(5, 3, 8)
    station_bottom = df.groupby('station_name')['utilization_rate'].mean().sort_values().head(10)
    station_bottom.plot(kind='barh', color='orange')
    plt.title('Bottom 10 Stations by Average Utilization', fontsize=14, fontweight='bold')
    plt.xlabel('Average Utilization Rate')
    plt.ylabel('Station Name')

    # 10. Utilization by Time Period
    ax9 = plt.subplot(5, 3, 9)
    period_avg = df.groupby('time_period')['utilization_rate'].mean()
    period_avg.plot(kind='bar', color='teal')
    plt.title('Average Utilization by Time Period', fontsize=14, fontweight='bold')
    plt.xlabel('Time Period')
    plt.ylabel('Average Utilization Rate')
    plt.xticks(rotation=45)

    # 11. Utilization vs Price
    ax10 = plt.subplot(5, 3, 10)
    sns.scatterplot(data=df.sample(10000), x='current_price', y='utilization_rate', alpha=0.5)
    plt.title('Utilization Rate vs Current Price', fontsize=14, fontweight='bold')
    plt.xlabel('Price ($ per kWh)')
    plt.ylabel('Utilization Rate')

    # 12. Utilization vs Traffic Congestion
    ax11 = plt.subplot(5, 3, 11)
    sns.boxplot(data=df, x='congestion_level', y='utilization_rate')
    plt.title('Utilization Rate by Traffic Congestion', fontsize=14, fontweight='bold')
    plt.xlabel('Traffic Congestion Level')
    plt.ylabel('Utilization Rate')

    # 13. Utilization by Weekend/Weekday
    ax12 = plt.subplot(5, 3, 12)
    weekend_avg = df.groupby('weekend')['utilization_rate'].mean()
    weekend_avg.index = ['Weekday', 'Weekend']
    weekend_avg.plot(kind='bar', color=['blue', 'green'])
    plt.title('Average Utilization: Weekend vs Weekday', fontsize=14, fontweight='bold')
    plt.xlabel('Day Type')
    plt.ylabel('Average Utilization Rate')
    plt.xticks(rotation=0)

    # 14. Heatmap of Utilization by Hour and Day
    ax13 = plt.subplot(5, 3, 13)
    pivot_table = df.pivot_table(
        values='utilization_rate',
        index='hour',
        columns='day_of_week',
        aggfunc='mean'
    )
    sns.heatmap(pivot_table, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax13)
    plt.title('Average Utilization: Hour vs Day of Week', fontsize=14, fontweight='bold')
    plt.xlabel('Day of Week (0=Monday, 6=Sunday)')
    plt.ylabel('Hour of Day')

    # 15. Correlation Matrix
    ax14 = plt.subplot(5, 3, (14, 15))
    numeric_cols_for_corr = ['utilization_rate', 'power_output_kw', 'ports_total',
                             'temperature_f', 'precipitation_mm', 'traffic_congestion_index',
                             'current_price', 'hour', 'weekend']
    corr_matrix = df[numeric_cols_for_corr].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax14)
    plt.title('Correlation Matrix of Key Variables', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/original data/eda_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✅ EDA visualizations saved to Google Drive")

    return


perform_eda(df_cleaned)
```

+++ {"id": "O9zCnNQHqpid"}

Running a linear Regression Model by creating a user defined function first that identifies key drivers of charging demand then train the model to predict changing demand.

```{code-cell} ipython3
:id: oKek74UflcZD

def regression_analysis(df):
    """
    Performing regression analysis to identify key drivers of charging demand
    """
    print("\n" + "="*50)
    print("REGRESSION ANALYSIS")
    print("="*50)

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import statsmodels.api as sm

    # Preparing features for modeling
    print("\n🔧 Preparing features for modeling...")

    # Selecting features for modeling
    feature_cols = [
        'power_output_kw', 'ports_total', 'temperature_f',
        'precipitation_mm', 'traffic_congestion_index', 'current_price',
        'hour', 'weekend', 'is_peak_hour'
    ]

    # Adding encoded categorical variables
    df_model = df.copy()

    # Labeling encode categorical variables
    le_network = LabelEncoder()
    le_city = LabelEncoder()
    le_charger = LabelEncoder()
    le_weather = LabelEncoder()

    df_model['network_encoded'] = le_network.fit_transform(df_model['network'])
    df_model['city_encoded'] = le_city.fit_transform(df_model['city'])
    df_model['charger_type_encoded'] = le_charger.fit_transform(df_model['charger_type'])
    df_model['weather_encoded'] = le_weather.fit_transform(df_model['weather_category'])

    # Adding encoded features
    feature_cols.extend(['network_encoded', 'city_encoded', 'charger_type_encoded', 'weather_encoded'])

    # Preparing X and y
    X = df_model[feature_cols]
    y = df_model['utilization_rate']

    # Handling any remaining missing values
    X = X.fillna(X.median())

    # Spliting the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training set size: {len(X_train):,}")
    print(f"Test set size: {len(X_test):,}")

    # Scaling the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training multiple models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.01),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    }

    results = {}

    print("\n" + "="*50)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*50)

    for name, model in models.items():
        # Training the model
        model.fit(X_train_scaled, y_train)

        # Making predictions
        y_pred = model.predict(X_test_scaled)

        # Calculating metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results[name] = {
            'Model': model,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }

        print(f"\n{name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R²: {r2:.4f}")

    # Feature importance analysis
    print("\n" + "="*50)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*50)

    # Getting feature importance from Random Forest
    rf_model = results['Random Forest']['Model']
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)

    print("\nTop 10 Most Important Features (Random Forest):")
    print(feature_importance.head(10))

    # Plotting feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance.head(15), x='Importance', y='Feature')
    plt.title('Top 15 Feature Importance - Random Forest', fontsize=16, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/original data/feature_importance.png', dpi=300)
    plt.show()

    # Statistical analysis with statsmodels
    print("\n" + "="*50)
    print("STATISTICAL ANALYSIS (OLS Regression)")
    print("="*50)

    # Adding constant for statsmodels
    X_train_sm = sm.add_constant(X_train_scaled)
    sm_model = sm.OLS(y_train, X_train_sm).fit()

    print(sm_model.summary().tables[1])

    # Creating coefficient DataFrame
    coef_df = pd.DataFrame({
        'Feature': ['const'] + feature_cols,
        'Coefficient': sm_model.params,
        'P-Value': sm_model.pvalues
    }).sort_values('Coefficient', ascending=False)

    print("\nTop 10 Positive Coefficients:")
    print(coef_df[coef_df['Coefficient'] > 0].head(10))

    print("\nTop 10 Negative Coefficients:")
    print(coef_df[coef_df['Coefficient'] < 0].head(10))

    return results, feature_importance, sm_model
```

+++ {"id": "wM_0F6TGsDxX"}

Performing regression analysis using sample data of the that is 10% of the cleaned data for faster execution and observe the computed results so as to make amendments before full scale computation that is, when anomalies are observed.

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
  height: 1000
id: 4WvMPNOUsEnR
outputId: 0904b2f7-659e-4fed-cf65-d33c0888f517
---

print("\n" + "="*50)
print("SAMPLING DATA FOR FASTER REGRESSION ANALYSIS")
print("="*50)

# Sampling 10% of the data for faster regression
df_sample = df_cleaned.sample(frac=0.1, random_state=42)
print(f"Sampled {len(df_sample):,} records for regression analysis")

# Running regression analysis
reg_results, feature_importance, sm_model = regression_analysis(df_sample)
```

+++ {"id": "ish2v6tgHPIr"}

Performing a linear regression model on the whole data set.

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
  height: 1000
id: 4yi_PY-livb5
outputId: 7af5ffb5-f43d-451b-a25b-91db1c8de169
---


# using 100% of the data to perform regression
df_pop = df_cleaned
print(f"Sampled {len(df_pop):,} records for regression analysis")

# Running regression analysis
reg_results, feature_importance, sm_model = regression_analysis(df_pop)
```

+++ {"id": "vQhd-Dgou68O"}

Perfoming a time series model on utilisations rates

```{code-cell} ipython3
---
colab:
  base_uri: https://localhost:8080/
  height: 176
id: MNwgxgFrBzfB
outputId: 8db7dc07-b3de-4662-f899-68f63d883f71
---
def time_series_analysis(df):
    """
    Performing time series analysis on utilization rates
    """
    print("\n" + "="*50)
    print("TIME SERIES ANALYSIS")
    print("="*50)

    # Aggregating by timestamp
    df_time = df.groupby('timestamp').agg({
        'utilization_rate': 'mean',
        'station_id': 'count',
        'current_price': 'mean',
        'temperature_f': 'mean'
    }).rename(columns={'station_id': 'active_stations'}).reset_index()

    # Setting timestamp as index
    df_time.set_index('timestamp', inplace=True)

    # Resampling to daily frequency
    df_daily = df_time.resample('D').mean()

    # Plotting time series
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))

    # Daily average utilization
    axes[0].plot(df_daily.index, df_daily['utilization_rate'], color='blue', linewidth=1)
    axes[0].set_title('Daily Average Utilization Rate', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Utilization Rate')
    axes[0].grid(True, alpha=0.3)

    # 7-day rolling average
    df_daily['utilization_ma7'] = df_daily['utilization_rate'].rolling(window=7).mean()
    axes[1].plot(df_daily.index, df_daily['utilization_rate'], alpha=0.3, color='gray', linewidth=0.5)
    axes[1].plot(df_daily.index, df_daily['utilization_ma7'], color='red', linewidth=2)
    axes[1].set_title('Daily Utilization with 7-Day Moving Average', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Utilization Rate')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(['Daily', '7-Day MA'])

    # Activing stations over time
    axes[2].plot(df_daily.index, df_daily['active_stations'], color='green', linewidth=1)
    axes[2].set_title('Number of Active Stations Over Time', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Active Stations')
    axes[2].set_xlabel('Date')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/original data/time_series_analysis.png', dpi=300)
    plt.show()

    # Decomposition
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose

        # Filling any missing values
        df_daily_filled = df_daily['utilization_rate'].fillna(method='ffill').fillna(method='bfill')

        # Decomposing (need at least 2 periods)
        decomposition = seasonal_decompose(df_daily_filled, model='additive', period=7)

        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        decomposition.observed.plot(ax=axes[0], title='Observed')
        decomposition.trend.plot(ax=axes[1], title='Trend')
        decomposition.seasonal.plot(ax=axes[2], title='Seasonal')
        decomposition.resid.plot(ax=axes[3], title='Residual')

        plt.tight_layout()
        plt.savefig('/content/drive/MyDrive/original data/time_series_decomposition.png', dpi=300)
        plt.show()

    except Exception as e:
        print(f"Could not perform time series decomposition: {e}")

    return df_daily

# Performing time series analysis
df_daily = time_series_analysis(df_cleaned)
```

```{code-cell} ipython3
:id: 9QSujySFCt5B


```
