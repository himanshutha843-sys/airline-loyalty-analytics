# ✈️ Airline Loyalty Program — Customer Churn Prediction & Retention Analytics

> **End-to-end analytics platform** that predicts customer churn, segments loyalty members, and generates personalized retention actions — built for a business analytics competition.

---

## 🏆 Key Results

| Metric | Value |
|--------|-------|
| Best Model ROC AUC | **0.9762** (Random Forest) |
| XGBoost AUC | **0.9734** |
| Accuracy | **96.4%** |
| Churners correctly identified | **87.9% recall** |
| Revenue at risk identified | **$16.6M CLV** |
| Customers scored | **16,737** |
| Features engineered | **61** |

---

## 📌 Problem Statement

An airline's loyalty program is experiencing **accelerating churn** — cancellations grew 15× from 43 in 2013 to 645 in 2018. This project builds a complete analytics solution to:

1. **Predict** which members will churn (with probability scores)
2. **Identify** high-value customers at risk
3. **Segment** members into actionable groups
4. **Recommend** personalized retention interventions
5. **Visualize** everything in a Streamlit dashboard for marketing managers

---

## 💡 Key Business Insights

- **50% of churners leave within 8 months** of joining — the retention window is narrow
- **Flight activity in the last 3 months** is the strongest churn predictor (49.5% importance)
- **CLV does NOT predict churn** — correlation = -0.008. Behavioral engagement does
- **Silent High Value** segment (18.9% of members, $24.2M CLV) has a **49% churn rate** — the most urgent business risk
- Gender, salary, and education have near-zero predictive power — common assumptions are wrong here

---

## 🗂️ Project Structure

```
airline_loyalty/
├── data/
│   ├── raw/                          # Original CSVs (not committed)
│   └── processed/
│       ├── master_clean.csv          # Cleaned + engineered features
│       ├── master_scored.csv         # + Churn probability scores
│       └── master_final.csv          # + Segments + retention actions
│
├── src/
│   ├── 01_data_pipeline.py           # Cleaning + 61 feature engineering
│   ├── 02_eda.py                     # 5-block EDA, 12 charts
│   ├── 03_churn_model.py             # LR + Random Forest + XGBoost + SHAP
│   ├── 04_segmentation.py            # RFM + K-Means + Retention Engine
│   └── 05_report.py                  # Executive report generator
│
├── dashboard/
│   └── app.py                        # 4-page Streamlit dashboard
│
├── models/
│   ├── xgboost_churn.pkl             # Saved XGBoost model
│   ├── random_forest_churn.pkl       # Saved Random Forest model
│   └── scaler.pkl                    # StandardScaler
│
├── outputs/
│   ├── charts/                       # 12 EDA + model charts (PNG)
│   ├── model_comparison.csv          # Model performance table
│   ├── segment_summary.csv           # Segment profiles
│   ├── top20_retention_actions.csv   # Highest priority customers
│   └── reports/
│       └── Executive_Report.txt      # Full 8-section report
│
└── run_all.py                        # One-command full pipeline runner
```

---

## 🚀 Quick Start

### 1. Clone and setup

```bash
git clone https://github.com/yourusername/airline-loyalty-analytics.git
cd airline-loyalty-analytics
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

### 2. Add your data

Place the 4 CSV files into `data/raw/`:
- `Customer_Loyalty_History.csv`
- `Customer_Flight_Activity.csv`
- `Calendar.csv`
- `Airline_Loyalty_Data_Dictionary.csv`

### 3. Run the full pipeline

```bash
python run_all.py
```

This runs all 5 steps sequentially (~40 seconds total):
```
[OK] Data Pipeline + Feature Engineering    2.6s
[OK] Exploratory Data Analysis              4.7s
[OK] Churn Prediction Models               14.1s
[OK] Segmentation + Retention Engine       18.9s
[OK] Executive Report                       0.7s
```

### 4. Launch the dashboard

```bash
cd dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
xgboost>=2.0
imbalanced-learn>=0.11
shap>=0.43
streamlit>=1.28
plotly>=5.17
joblib>=1.3
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🧠 Methodology

### Data Cleaning
| Issue | Fix | Business Reason |
|-------|-----|-----------------|
| 20 negative salary values | Nullified | Impossible values |
| 3,871 duplicate flight rows | Deduplicated (keep last) | ETL re-run artifacts |
| 4,258 missing salaries | Median imputation + flag | Preserve rows; signal non-disclosure |
| Null cancellation dates | Labeled as Active (churn=0) | Structural null, not missing data |

### Churn Definition
```
churn = 1  if Cancellation Year is not null  (confirmed cancellation)
churn = 0  if Cancellation Year is null       (active as of Dec 2018)
```
Class imbalance (88% / 12%) handled with **SMOTE** oversampling on training data.

### Feature Engineering (61 features)
- **Recency**: flights_last3m, flights_last6m, recency_drop
- **Frequency**: avg_flights_per_month, active_months, activity_rate
- **Monetary**: CLV, total_points_earned, redemption_ratio
- **Trend**: flight_trend, flight_trend_pct (2017 vs 2018 comparison)
- **Loyalty**: tenure_months, tier_encoded, is_promo_member
- **Log transforms**: log_CLV, log_total_flights_all, log_total_points_earned

### Models
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 89.96% | 56.03% | 86.68% | 68.06% | 0.9421 |
| **Random Forest** | **96.42%** | **83.83%** | **87.89%** | **85.82%** | **0.9762** |
| XGBoost | 96.57% | 85.82% | 86.44% | 86.13% | 0.9734 |

Champion model: **Random Forest** (highest ROC AUC, best precision-recall balance)
Scoring model: **XGBoost** (used for customer probability scores + SHAP interpretability)

---

## 👥 Customer Segments

| Segment | Members | Avg CLV | Churn Rate | CLV Share | Priority |
|---------|---------|---------|------------|-----------|----------|
| VIP Loyalist | 8,677 | $6,391 | 2% | 41.5% | Maintain |
| Growth Potential | 1,011 | $27,603 | 5% | 20.9% | Invest |
| Silent High Value | 3,168 | $7,644 | **49%** | 18.1% | 🚨 URGENT |
| Reward Hunter | 3,175 | $6,504 | 8% | 15.4% | Engage |
| Dormant At-Risk | 706 | $7,761 | 10% | 4.1% | Win-back |

---

## 📊 Dashboard Pages

| Page | Content |
|------|---------|
| Executive Overview | KPIs, segment distribution, cancellation trend, revenue at risk |
| Churn Center | Filterable churn risk table, probability distribution, top drivers |
| Customer Segments | Interactive scatter, tier composition, segment profile cards |
| Retention Action Center | Priority queue with downloadable CSV, CFO/CMO recommendations |

---

## 🎯 Executive Recommendations

### For the CFO
1. **Allocate $2.1M retention budget** → protect $16.6M at risk (2.4× ROI at 30% save rate)
2. **Restructure tiers around CLV quartiles** — current tier ≠ customer value
3. **Shift 15% of marketing to months 1–8** onboarding — 50% of churners leave in this window

### For the CMO
1. **Reactivate Silent High Value** — 3,168 members, $24.2M CLV, 49% churn rate
2. **Create a "Month 6 Milestone" campaign** — intercept at the median churn point
3. **Launch October pre-emptive campaign** — counter November/December cancellation spike

---

## 📈 Visualizations

All 12 charts saved to `outputs/charts/`:

| Chart | Description |
|-------|-------------|
| BlockA_Demographics.png | Tier, gender, education, marital, CLV, salary distributions |
| BlockB_Churn.png | Churners vs active across CLV, tenure, activity, flights |
| BlockC_FlightBehaviour.png | Flight metrics, points, distance, monthly trend |
| BlockD_Seasonality.png | Heatmap, cancellation months, enrollment vs cancellation trend |
| BlockE_Correlation.png | Full correlation matrix (19 features vs churn) |
| Model_ROC_Curves.png | ROC curves for all 3 models |
| Model_ConfusionMatrices.png | Confusion matrices for all 3 models |
| Model_FeatureImportance.png | XGBoost top 20 features |
| Model_SHAP_Summary.png | SHAP beeswarm plot |
| Model_SHAP_Bar.png | SHAP mean absolute importance |
| Segmentation_Elbow.png | K-Means elbow plot |
| Segmentation_Overview.png | 6-panel segmentation analysis |

---

## 🗒️ Resume Description

> Built an end-to-end customer analytics platform for an airline loyalty program (16,737 members, 389K flight records). Engineered 61 behavioral, engagement, and temporal features. Developed churn prediction models (Logistic Regression, Random Forest, XGBoost) achieving ROC AUC of 0.976, identifying $16.6M in at-risk customer lifetime value. Applied K-Means clustering and RFM analysis to segment customers into 5 actionable groups. Built a Smart Retention Engine generating personalized, priority-scored interventions for every customer. Delivered a 4-page Streamlit dashboard for marketing leadership with live filters and downloadable action queues. Produced CFO/CMO-ready executive recommendations with quantified ROI.

---

## 📁 Dataset

- **Source**: Airline Loyalty Program (anonymized)
- **Period**: January 2017 – December 2018
- **Customers**: 16,737 unique members
- **Flight records**: 389,065 (after deduplication)
- **Files**: Customer Loyalty History, Flight Activity, Calendar, Data Dictionary

> Data files are not included in this repository. Place CSVs in `data/raw/` before running.

---

## 🛠️ Tech Stack

`Python 3.10+` · `pandas` · `numpy` · `scikit-learn` · `XGBoost` · `SHAP` · `imbalanced-learn` · `matplotlib` · `seaborn` · `Streamlit` · `Plotly` · `joblib`

---

