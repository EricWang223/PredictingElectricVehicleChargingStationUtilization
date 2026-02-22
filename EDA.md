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

```{code-cell} ipython3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load the data from your local path
file_path = r"C:\Users\innoc\Desktop\Modules\part 1.2\DSCI 521 Data Analysis\Project\original data\ev_charging_station_data.csv"
df = pd.read_csv(file_path)

# Convert timestamp to datetime - CORRECTED
# Option 1: Let pandas infer format (recommended for ISO 8601)
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Option 2: If you want to specify the exact format (optional):
# df['timestamp'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d %H:%M:%S')

print("="*60)
print("EV CHARGING STATION DATA ANALYSIS")
print("Local Path:", file_path)
print("="*60)

# Verify the conversion
print(f"First timestamp: {df['timestamp'].iloc[0]}")
print(f"Last timestamp: {df['timestamp'].iloc[-1]}")
print(f"Data type of timestamp: {df['timestamp'].dtype}")
```

```{code-cell} ipython3
# 1. DISTRIBUTION OF UTILIZATION RATE
plt.figure(figsize=(10, 6))
plt.hist(df['utilization_rate'].dropna(), bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Utilization Rate (0-1 scale)')
plt.ylabel('Frequency')
plt.title('Distribution of Charging Station Utilization Rate')
plt.axvline(df['utilization_rate'].median(), color='red', linestyle='--', 
            label=f'Median: {df["utilization_rate"].median():.2f}')
plt.axvline(df['utilization_rate'].mean(), color='green', linestyle='--', 
            label=f'Mean: {df["utilization_rate"].mean():.2f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Calculate basic statistics
util_stats = df['utilization_rate'].describe()
print("\n=== UTILIZATION RATE STATISTICS ===")
print(util_stats)
```

```{code-cell} ipython3
# 2. UTILIZATION BY HOUR OF DAY (Line Chart)
plt.figure(figsize=(12, 6))
util_by_hour = df.groupby('hour_of_day')['utilization_rate'].mean()
plt.plot(util_by_hour.index, util_by_hour.values, marker='o', linewidth=2)
plt.fill_between(util_by_hour.index, util_by_hour.values, alpha=0.3)
plt.xlabel('Hour of Day (0-23)')
plt.ylabel('Average Utilization Rate')
plt.title('Average Charging Station Utilization by Hour of Day')
plt.axvspan(7, 9, alpha=0.2, color='orange', label='Morning Peak (7-9 AM)')
plt.axvspan(17, 20, alpha=0.2, color='red', label='Evening Peak (5-8 PM)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# Peak vs off-peak comparison
peak_util = df[df['is_peak_hour']]['utilization_rate'].mean()
offpeak_util = df[~df['is_peak_hour']]['utilization_rate'].mean()
print(f"\nPeak hour utilization: {peak_util:.3f}")
print(f"Off-peak utilization: {offpeak_util:.3f}")
print(f"Peak/Off-peak ratio: {peak_util/offpeak_util:.2f}")
```

```{code-cell} ipython3

```

```{code-cell} ipython3
# 3. UTILIZATION BY DAY OF WEEK (Heatmap-style Bar Chart)
plt.figure(figsize=(10, 6))
days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
util_by_day = df.groupby('day_of_week')['utilization_rate'].mean().reindex(range(7))

colors = plt.cm.viridis(np.linspace(0.3, 0.9, 7))
bars = plt.bar(days, util_by_day.values, color=colors, edgecolor='black')
plt.xlabel('Day of Week')
plt.ylabel('Average Utilization Rate')
plt.title('Average Utilization by Day of Week')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
             f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.show()

# Weekend vs weekday
weekend_util = df[df['is_weekend']]['utilization_rate'].mean()
weekday_util = df[~df['is_weekend']]['utilization_rate'].mean()
print(f"\nWeekday utilization: {weekday_util:.3f}")
print(f"Weekend utilization: {weekend_util:.3f}")
print(f"Weekday/Weekend ratio: {weekday_util/weekend_util:.2f}")
```

```{code-cell} ipython3
# 4. UTILIZATION BY WEATHER CONDITION (Box Plot)
plt.figure(figsize=(12, 6))
weather_order = df.groupby('weather_condition')['utilization_rate'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='weather_condition', y='utilization_rate', 
            order=weather_order, palette='coolwarm')
plt.xlabel('Weather Condition')
plt.ylabel('Utilization Rate')
plt.title('Charging Station Utilization by Weather Condition')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.show()

# Weather statistics
weather_stats = df.groupby('weather_condition')['utilization_rate'].agg(['mean', 'median', 'count'])
print("\n=== UTILIZATION BY WEATHER CONDITION ===")
print(weather_stats.sort_values('mean', ascending=False))
```

```{code-cell} ipython3
# 5. UTILIZATION BY STATION NETWORK
plt.figure(figsize=(12, 6))
network_order = df.groupby('network')['utilization_rate'].mean().sort_values(ascending=False).index
sns.boxplot(data=df, x='network', y='utilization_rate', order=network_order, palette='Set2')
plt.xlabel('Charging Network')
plt.ylabel('Utilization Rate')
plt.title('Charging Station Utilization by Network')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.show()

# Network statistics
network_stats = df.groupby('network')['utilization_rate'].agg(['mean', 'median', 'count'])
print("\n=== UTILIZATION BY NETWORK ===")
print(network_stats.sort_values('mean', ascending=False))
```

```{code-cell} ipython3
# 6. CORRELATION MATRIX (Heatmap) - Numerical variables only
numerical_cols = ['utilization_rate', 'temperature_f', 'precipitation_mm', 
                  'gas_price_per_gallon', 'traffic_congestion_index', 
                  'current_price', 'power_output_kw']
corr_matrix = df[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Key Numerical Variables')
plt.tight_layout()
plt.show()

# Top correlations with utilization rate
util_corr = corr_matrix['utilization_rate'].sort_values(ascending=False)
print("\n=== TOP CORRELATIONS WITH UTILIZATION RATE ===")
print(util_corr)
```

```{code-cell} ipython3
# 7. UTILIZATION BY LOCATION TYPE
plt.figure(figsize=(12, 6))
location_order = df.groupby('location_type')['utilization_rate'].mean().sort_values(ascending=False).index
sns.boxplot(data=df, x='location_type', y='utilization_rate', order=location_order, palette='viridis')
plt.xlabel('Location Type')
plt.ylabel('Utilization Rate')
plt.title('Charging Station Utilization by Location Type')
plt.xticks(rotation=45, ha='right')
plt.grid(True, alpha=0.3, axis='y')
plt.show()

# Location type statistics
location_stats = df.groupby('location_type')['utilization_rate'].agg(['mean', 'median', 'count'])
print("\n=== UTILIZATION BY LOCATION TYPE ===")
print(location_stats.sort_values('mean', ascending=False))
```

```{code-cell} ipython3
# 8. STATION STATUS DISTRIBUTION AND UTILIZATION
plt.figure(figsize=(10, 12))

# Subplot 1: Status distribution
plt.subplot(2, 1, 1)
status_counts = df['station_status'].value_counts()
colors = ['green', 'orange', 'red', 'gray']
plt.pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%', 
        colors=colors, startangle=90)
plt.title('Distribution of Station Status')

# Subplot 2: Utilization by status
plt.subplot(2, 1, 2)
status_order = df.groupby('station_status')['utilization_rate'].mean().sort_values(ascending=False).index
sns.boxplot(data=df, x='station_status', y='utilization_rate', order=status_order, palette=colors)
plt.xlabel('Station Status')
plt.ylabel('Utilization Rate')
plt.title('Utilization Rate by Station Status')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Status statistics
status_util = df.groupby('station_status')['utilization_rate'].agg(['mean', 'median', 'count'])
print("\n=== UTILIZATION BY STATION STATUS ===")
print(status_util)
```

```{code-cell} ipython3
# 9. TIME SERIES OF UTILIZATION (First 7 days of sample station)
sample_station = df[df['station_id'] == 'EV00001'].head(48*7)  # First week, 30-min intervals

plt.figure(figsize=(15, 6))
plt.plot(sample_station['timestamp'], sample_station['utilization_rate'], 
         marker='.', markersize=3, linewidth=0.5, alpha=0.7)
plt.xlabel('Timestamp')
plt.ylabel('Utilization Rate')
plt.title('Time Series of Utilization Rate - Station EV00001 (First Week)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Highlight peak hours
peak_periods = sample_station[sample_station['is_peak_hour']]['timestamp']
if len(peak_periods) > 0:
    for peak in peak_periods:
        plt.axvspan(peak - pd.Timedelta(minutes=15), peak + pd.Timedelta(minutes=15), 
                   alpha=0.2, color='red')

plt.tight_layout()
plt.show()

# Daily patterns
sample_station['date_str'] = sample_station['timestamp'].dt.date.astype(str)
daily_avg = sample_station.groupby('date_str')['utilization_rate'].mean()
print("\n=== DAILY AVERAGE UTILIZATION (Sample Station - First Week) ===")
print(daily_avg)

# 10. KEY INSIGHTS SUMMARY
print("="*60)
print("KEY INSIGHTS FROM PRELIMINARY ANALYSIS")
print("="*60)

insights = {
    "Overall Utilization": f"{df['utilization_rate'].mean():.3f} (mean)",
    "Peak vs Off-Peak": f"Peak: {peak_util:.3f}, Off-peak: {offpeak_util:.3f}",
    "Peak Hours Impact": f"{(peak_util/offpeak_util - 1)*100:.1f}% higher during peak hours",
    "Weekday vs Weekend": f"Weekday: {weekday_util:.3f}, Weekend: {weekend_util:.3f}",
    "Highest Utilization Weather": f"{weather_stats['mean'].idxmax()} ({weather_stats['mean'].max():.3f})",
    "Highest Utilization Network": f"{network_stats['mean'].idxmax()} ({network_stats['mean'].max():.3f})",
    "Highest Utilization Location": f"{location_stats['mean'].idxmax()} ({location_stats['mean'].max():.3f})",
    "Top Correlation with Utilization": f"{util_corr.index[1]}: {util_corr.iloc[1]:.3f}",
    "Data Quality": f"Missing values in utilization_rate: {df['utilization_rate'].isna().sum()}/{len(df)}",
}

for key, value in insights.items():
    print(f"• {key}: {value}")

print("\n" + "="*60)
print("ANALYSIS COMPLETE - READY FOR PROPOSAL INTEGRATION")
print("="*60)

# Additional dataset info
print(f"\nDataset Information:")
print(f"- Total rows: {len(df):,}")
print(f"- Total columns: {len(df.columns)}")
print(f"- Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"- Unique stations: {df['station_id'].nunique()}")
print(f"- Unique cities: {df['city'].nunique()}")
print(f"- Sampling interval: 30 minutes")
```

```{code-cell} ipython3
# 10b. MULTIPLE TIME SERIES EXEMPLARS - Showing Variation Across Stations
# Select a diverse sample of stations to demonstrate variability
np.random.seed(42)
sample_station_ids = np.random.choice(df['station_id'].unique(), size=4, replace=False)

fig, axes = plt.subplots(4, 1, figsize=(15, 16), sharex=False)
fig.suptitle(
    'Time Series Exemplars: Utilization Rate Variation Across Stations\n'
    '(First 7 Days, 30-Min Intervals)',
    fontsize=13,
    fontweight='bold'
)

for ax, station_id in zip(axes, sample_station_ids):
    station_data = df[df['station_id'] == station_id].head(48 * 7)
    ax.plot(
        station_data['timestamp'],
        station_data['utilization_rate'],
        marker='.',
        markersize=2,
        linewidth=0.6,
        alpha=0.8
    )
    ax.set_title(f'Station: {station_id}', fontsize=10)
    ax.set_ylabel('Utilization Rate')
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=30)

axes[-1].set_xlabel('Timestamp')
plt.tight_layout()
plt.show()

# Summary statistics per sampled station
print("\n=== UTILIZATION STATISTICS FOR SAMPLED STATIONS ===")
for station_id in sample_station_ids:
    station_data = df[df['station_id'] == station_id]['utilization_rate']
    print(
        f"{station_id}: mean={station_data.mean():.3f}, "
        f"std={station_data.std():.3f}, "
        f"min={station_data.min():.3f}, "
        f"max={station_data.max():.3f}"
    )
```

```{code-cell} ipython3
# EDA INTERPRETATION AND IMPLICATIONS FOR REGRESSION MODELING
print("=" * 65)
print("EDA INTERPRETATION & IMPLICATIONS FOR REGRESSION MODELING")
print("=" * 65)

interpretation = """
KEY FINDINGS AND THEIR MODELING IMPLICATIONS
--------------------------------------------

1. TRAFFIC CONGESTION INDEX (r = 0.436 — strongest predictor)
   Higher road congestion correlates with higher EV charging utilization,
   likely because drivers charge when they cannot travel efficiently.
   This feature is a strong candidate for the regression model; however,
   congestion may be endogenous (busy periods drive both congestion and
   charging demand), which could inflate its coefficient. A lagged version
   of the congestion index or time-of-day interaction terms may help
   disentangle the relationship.

2. GAS PRICE (r = 0.167 — moderate predictor)
   As gasoline becomes more expensive, EV charging demand rises — a
   classic substitution effect. This variable is expected to be more
   stable over short timescales, making it suitable as a baseline
   economic feature. Potential challenge: gas prices vary slowly, so
   their signal may be absorbed by temporal features (hour, day) during
   model training.

3. CURRENT PRICE (r = 0.115 — weaker predictor)
   Surprisingly, charging price shows only a weak positive correlation
   with utilization, suggesting demand is relatively inelastic or that
   price reflects peak-hour premium pricing (reverse causation). This
   warrants careful treatment — it may be more useful as a pricing-policy
   variable than a predictive feature.

4. TEMPORAL PATTERNS (Hour of Day, Day of Week)
   Clear morning (7-9 AM) and evening (5-8 PM) peaks suggest strong
   time-of-day seasonality. Encoding hour and day as cyclical features
   (sin/cos transforms) or one-hot encoding them will be critical for
   capturing these non-linear patterns in a linear regression framework.

5. LOCATION TYPE AND NETWORK
   Shopping Centers and Highway Corridors show the highest utilization.
   These categorical variables should be encoded (e.g., target encoding
   or one-hot) and may benefit from interaction terms with temporal
   features (e.g., weekend x shopping center).

6. VARIABILITY ACROSS STATIONS (Time Series Exemplars)
   Individual stations exhibit high variance even over short windows.
   A single aggregate model may underfit station-level dynamics; a
   station-level fixed effect or hierarchical approach could be valuable.

STRATEGY FOR REGRESSION MODEL DEVELOPMENT
------------------------------------------
- Begin with a baseline OLS model using the top correlated numerical
  features and encoded categoricals.
- Address multicollinearity (e.g., between hour_of_day and congestion)
  using VIF analysis and regularization (Ridge/Lasso).
- Explore interaction terms (time x location, congestion x gas price).
- Evaluate whether a station-level random effect improves performance.
- Use cross-validation stratified by station to avoid data leakage.
"""
print(interpretation)
```

```{code-cell} ipython3
# Top correlations
util_corr = corr_matrix['utilization_rate'].sort_values(ascending=False)
print("\n=== TOP CORRELATIONS WITH UTILIZATION ===")
for i, (feature, corr) in enumerate(util_corr.items()):
    if feature != 'utilization_rate':
        print(f"{i}. {feature}: {corr:.3f}")
```

```{code-cell} ipython3
# Network rankings
network_stats = df.groupby('network')['utilization_rate'].mean().sort_values(ascending=False)
print("\n=== NETWORK UTILIZATION RANKING ===")
for i, (network, util) in enumerate(network_stats.items(), 1):
    print(f"{i}. {network}: {util:.3f}")
```

```{code-cell} ipython3
# Location type rankings
location_stats = df.groupby('location_type')['utilization_rate'].mean().sort_values(ascending=False)
print("\n=== LOCATION TYPE UTILIZATION RANKING ===")
for i, (location, util) in enumerate(location_stats.items(), 1):
    print(f"{i}. {location}: {util:.3f}")

print("\n" + "="*60)
print("ANALYSIS COMPLETE - READY FOR PROPOSAL INTEGRATION")
print("="*60)
```

```{code-cell} ipython3
# FEATURE ENGINEERING AND SELECTION INFORMED BY EDA
print("=" * 65)
print("FEATURE ENGINEERING & SELECTION INFORMED BY EDA")
print("=" * 65)

feature_discussion = """
CANDIDATE FEATURES AND ENGINEERING DECISIONS
---------------------------------------------

NUMERICAL FEATURES (retain as-is or transform):
  - traffic_congestion_index : highest correlation; use directly
  - gas_price_per_gallon     : use directly; consider log-transform
  - current_price            : retain; monitor for reverse causation
  - temperature_f            : low correlation; may interact with season
  - precipitation_mm         : low correlation; evaluate post VIF check
  - power_output_kw          : near-zero correlation; likely not useful alone

TEMPORAL FEATURES (engineer from timestamp):
  - hour_sin / hour_cos      : sin(2*pi*hour/24), cos(2*pi*hour/24)
  - day_sin  / day_cos       : sin(2*pi*day/7),   cos(2*pi*day/7)
  - is_peak_hour             : binary flag (already present)
  - is_weekend               : binary flag (already present)

CATEGORICAL FEATURES (encode):
  - network           : one-hot or target encoding
  - location_type     : one-hot or target encoding
  - weather_condition : one-hot (or ordinal if severity ordering applies)
  - station_status    : one-hot

POTENTIAL INTERACTION TERMS:
  - is_peak_hour * traffic_congestion_index
  - is_weekend * location_type
  - gas_price_per_gallon * current_price

FEATURES TO EVALUATE FOR REMOVAL (low signal):
  - precipitation_mm, power_output_kw, temperature_f
  (subject to VIF and permutation importance analysis)

EDA-DRIVEN HYPOTHESES FOR MODEL SELECTION:
  - Strong temporal periodicity suggests tree-based or regularized
    regression may outperform plain OLS.
  - Station-level variance (visible in time series exemplars) suggests
    a mixed-effects or station fixed-effects model may be warranted.
  - Weak price elasticity suggests a dynamic or segmented pricing
    sub-model may be needed alongside the utilization prediction model.
"""
print(feature_discussion)
```
