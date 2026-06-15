# ============================================================
# 01_DATA_PIPELINE.PY
# Data Cleaning + Feature Engineering
# Airline Loyalty Program — Competition Analytics
# ============================================================

import pandas as pd
import numpy as np
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("data/processed", exist_ok=True)

# ── Load raw data ────────────────────────────────────────────
loyalty  = pd.read_csv("data/raw/Customer_Loyalty_History.csv")
flights  = pd.read_csv("data/raw/Customer_Flight_Activity.csv")
calendar = pd.read_csv("data/raw/Calendar.csv")

print(f"Raw loyalty:  {loyalty.shape}")
print(f"Raw flights:  {flights.shape}")

# ── CLEAN 1: Negative salary → NaN ──────────────────────────
loyalty.loc[loyalty["Salary"] < 0, "Salary"] = np.nan

# ── CLEAN 2: Remove duplicate flight rows ────────────────────
flights = (flights.sort_values(["Loyalty Number","Year","Month"])
                  .drop_duplicates(subset=["Loyalty Number","Year","Month"],
                                   keep="last"))

# ── CLEAN 3: Churn flag + tenure ────────────────────────────
DATA_END_YEAR, DATA_END_MONTH = 2018, 12
loyalty["churn"] = loyalty["Cancellation Year"].notna().astype(int)
loyalty["enroll_month_abs"] = loyalty["Enrollment Year"]*12 + loyalty["Enrollment Month"]
loyalty["cancel_month_abs"] = np.where(
    loyalty["churn"] == 1,
    loyalty["Cancellation Year"]*12 + loyalty["Cancellation Month"],
    DATA_END_YEAR*12 + DATA_END_MONTH
)
loyalty["tenure_months"]  = (loyalty["cancel_month_abs"] - loyalty["enroll_month_abs"]).clip(lower=1)
loyalty["months_to_churn"] = np.where(loyalty["churn"]==1, loyalty["tenure_months"], np.nan)

# ── CLEAN 4: Salary imputation ───────────────────────────────
salary_median = loyalty["Salary"].median()
loyalty["salary_known"] = loyalty["Salary"].notna().astype(int)
loyalty["Salary"]       = loyalty["Salary"].fillna(salary_median)

# ── CLEAN 5: Encodings ───────────────────────────────────────
loyalty["tier_encoded"]    = loyalty["Loyalty Card"].map({"Star":1,"Nova":2,"Aurora":3})
loyalty["gender_encoded"]  = (loyalty["Gender"]=="Male").astype(int)
loyalty["is_promo_member"] = (loyalty["Enrollment Type"]=="2018 Promotion").astype(int)
loyalty["edu_encoded"]     = loyalty["Education"].map({
    "High School or Below":1,"College":2,"Bachelor":3,"Master":4,"Doctor":5})

# ── FEATURE ENGINEERING: Flight aggregates ───────────────────
# Full history aggregates
flight_agg = flights.groupby("Loyalty Number").agg(
    total_flights_all        = ("Total Flights",               "sum"),
    total_distance_all       = ("Distance",                    "sum"),
    total_points_earned      = ("Points Accumulated",          "sum"),
    total_points_redeemed    = ("Points Redeemed",             "sum"),
    total_dollar_redeemed    = ("Dollar Cost Points Redeemed", "sum"),
    avg_flights_per_month    = ("Total Flights",               "mean"),
    active_months            = ("Total Flights",  lambda x: (x>0).sum()),
    months_on_record         = ("Total Flights",               "count"),
    max_flights_single_month = ("Total Flights",               "max"),
).reset_index()

# Recency features — last 3 and 6 months of data
f17 = flights[flights["Year"]==2017]
f18 = flights[flights["Year"]==2018]

# Last 6 months = 2018 H2 (Jul–Dec)
last6 = flights[(flights["Year"]==2018) & (flights["Month"]>=7)]
last3 = flights[(flights["Year"]==2018) & (flights["Month"]>=10)]

# First 6 months = 2017 H1
first6 = flights[(flights["Year"]==2017) & (flights["Month"]<=6)]

def agg_period(df, suffix):
    return (df.groupby("Loyalty Number")
              .agg(**{
                  f"flights_{suffix}":  ("Total Flights", "sum"),
                  f"points_{suffix}":   ("Points Accumulated", "sum"),
                  f"distance_{suffix}": ("Distance", "sum"),
              })
              .reset_index())

agg_last6  = agg_period(last6,  "last6m")
agg_last3  = agg_period(last3,  "last3m")
agg_first6 = agg_period(first6, "first6m")
agg_2017   = agg_period(f17,    "2017")
agg_2018   = agg_period(f18,    "2018")

# Merge all feature sets
flight_features = flight_agg.copy()
for df in [agg_last6, agg_last3, agg_first6, agg_2017, agg_2018]:
    flight_features = flight_features.merge(df, on="Loyalty Number", how="left")
flight_features = flight_features.fillna(0)

# Derived features
flight_features["redemption_ratio"] = np.where(
    flight_features["total_points_earned"] > 0,
    flight_features["total_points_redeemed"] / flight_features["total_points_earned"], 0)

flight_features["activity_rate"] = (
    flight_features["active_months"] / flight_features["months_on_record"])

flight_features["flight_trend"] = (
    flight_features["flights_2018"] - flight_features["flights_2017"])

flight_features["flight_trend_pct"] = np.where(
    flight_features["flights_2017"] > 0,
    (flight_features["flights_2018"] - flight_features["flights_2017"]) / flight_features["flights_2017"],
    0).clip(-2, 2)

flight_features["points_burn_rate"] = np.where(
    flight_features["total_points_earned"] > 0,
    flight_features["total_dollar_redeemed"] / flight_features["total_points_earned"], 0)

flight_features["recency_drop"] = (
    flight_features["flights_first6m"] - flight_features["flights_last6m"])

# ── MASTER ABT ────────────────────────────────────────────────
master = loyalty.merge(flight_features, on="Loyalty Number", how="left")

# Log-transform skewed features
for col in ["CLV","total_points_earned","total_flights_all","total_distance_all"]:
    master[f"log_{col}"] = np.log1p(master[col])

# CLV segments (quintiles)
master["clv_segment"] = pd.qcut(master["CLV"], q=5,
    labels=["Very Low","Low","Medium","High","Very High"])

print(f"\nMaster ABT shape: {master.shape}")
print(f"Churn rate: {master['churn'].mean()*100:.1f}%")
print(f"Columns: {list(master.columns)}")
print(f"\nNull check:")
print(master.isnull().sum()[master.isnull().sum()>0])

master.to_csv("data/processed/master_clean.csv", index=False)
flights.to_csv("data/processed/flights_clean.csv", index=False)
print("\n[ok] Pipeline complete — master_clean.csv saved")
