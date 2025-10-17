# ============================================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("✅ Libraries imported successfully!")


# ============================================================================
# STEP 2: LOAD DATASET
# ============================================================================
"""
DATASET SOURCE: 
Kaggle: https://www.kaggle.com/datasets/ulrikthygepedersen/co2-emissions-by-country/data
"""

# Load dataset
df = pd.read_csv('co2_emissions_kt_by.country.csv')

print("\n✅ Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())


# ============================================================================
# STEP 3: DATA CLEANING & PREPARATION
# ============================================================================
print("\n" + "="*70)
print("DATA CLEANING & PREPARATION")
print("="*70)

# Rename columns for easier access
df.rename(columns={
    'Country Name': 'Country',
    'Country Code': 'Country_Code',
    'CO2 emissions (kt)': 'CO2_kt'
}, inplace=True)

# Keep relevant columns only
df = df[['Country', 'Country_Code', 'Year', 'CO2_kt']]

# Drop missing values
df = df.dropna()

# Sort by Year
df = df.sort_values(by=['Country', 'Year']).reset_index(drop=True)

print("\n✅ Cleaned dataset preview:")
print(df.head())


# ============================================================================
# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*70)
print("EXPLORATORY DATA ANALYSIS")
print("="*70)

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Missing values check
print("\nMissing Values:")
print(df.isnull().sum())

# Global emissions trend over time
global_trend = df.groupby('Year')['CO2_kt'].sum().reset_index()

plt.figure(figsize=(10, 6))
sns.lineplot(data=global_trend, x='Year', y='CO2_kt', color='#e74c3c')
plt.title('🌍 Global CO₂ Emissions Over Time (kt)', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('CO₂ Emissions (kilotonnes)')
plt.tight_layout()
plt.savefig('global_emissions_trend.png', dpi=300)
print("✅ Saved: global_emissions_trend.png")
plt.show()

# Top 10 emitters (most recent year)
latest_year = df['Year'].max()
top_emitters = df[df['Year'] == latest_year].sort_values('CO2_kt', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=top_emitters, x='CO2_kt', y='Country', palette='Reds_r')
plt.title(f'Top 10 CO₂ Emitters ({latest_year})', fontsize=14, fontweight='bold')
plt.xlabel('CO₂ Emissions (kilotonnes)')
plt.tight_layout()
plt.savefig('top_emitters.png', dpi=300)
print("✅ Saved: top_emitters.png")
plt.show()


# ============================================================================
# STEP 5: COUNTRY-SPECIFIC MODELING (Example: USA)
# ============================================================================
print("\n" + "="*70)
print("MODEL TRAINING: Predict Future CO₂ for a Country")
print("="*70)

# Example: Choose a country (you can change this)
country_name = 'United States'

country_df = df[df['Country'].str.contains(country_name, case=False)].copy()

if country_df.empty:
    print(f"⚠️ No data found for '{country_name}'. Try another country.")
else:
    X = country_df[['Year']]
    y = country_df['CO2_kt']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models
    lr_model = LinearRegression()
    rf_model = RandomForestRegressor(n_estimators=200, random_state=42)

    lr_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train_scaled, y_train)

    # Predictions
    lr_pred = lr_model.predict(X_test_scaled)
    rf_pred = rf_model.predict(X_test_scaled)

    # Metrics
    def metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return mae, rmse, r2

    lr_mae, lr_rmse, lr_r2 = metrics(y_test, lr_pred)
    rf_mae, rf_rmse, rf_r2 = metrics(y_test, rf_pred)

    print(f"\n📊 Linear Regression R²: {lr_r2:.3f}")
    print(f"📊 Random Forest R²: {rf_r2:.3f}")

    best_model = rf_model if rf_r2 > lr_r2 else lr_model
    model_name = "Random Forest" if rf_r2 > lr_r2 else "Linear Regression"

    print(f"\n🏆 Best Model for {country_name}: {model_name}")

    # Predictions for future years
    future_years = pd.DataFrame({'Year': np.arange(2024, 2031)})
    future_scaled = scaler.transform(future_years)
    future_preds = best_model.predict(future_scaled)

    future_df = pd.DataFrame({'Year': future_years['Year'], 'Predicted_CO2_kt': future_preds})
    print("\n📈 Predicted CO₂ Emissions (kt):")
    print(future_df)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(country_df['Year'], country_df['CO2_kt'], label='Historical', color='#3498db')
    plt.plot(future_df['Year'], future_df['Predicted_CO2_kt'], label='Predicted', linestyle='--', color='#e74c3c')
    plt.title(f'{country_name}: CO₂ Emissions Prediction (kt)', fontsize=14, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('CO₂ Emissions (kilotonnes)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{country_name}_emission_prediction.png', dpi=300)
    print(f"✅ Saved: {country_name}_emission_prediction.png")
    plt.show()


# ============================================================================
# STEP 6: SAVE MODEL (Optional)
# ============================================================================
import pickle

with open('country_co2_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('year_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\n✅ Model and scaler saved successfully!")
