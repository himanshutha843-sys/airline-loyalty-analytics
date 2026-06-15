# ============================================================
# 05_REPORT.PY — Executive Report + Presentation Structure
# ============================================================

import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")

master = pd.read_csv("data/processed/master_final.csv")
model_results = pd.read_csv("outputs/model_comparison.csv")

total         = len(master)
churned       = master["churn"].sum()
churn_rate    = master["churn"].mean()*100
high_risk     = (master["churn_risk_tier"]=="High Risk").sum()
rev_at_risk   = master[master["churn_risk_tier"]=="High Risk"]["CLV"].sum()
total_clv     = master["CLV"].sum()
avg_clv_churner = master[master["churn"]==1]["CLV"].mean()
median_churn_tenure = master[master["churn"]==1]["months_to_churn"].median()
silent_hv     = master[master["segment"]=="Silent High Value"]

report = f"""
╔══════════════════════════════════════════════════════════════════╗
║   AIRLINE LOYALTY PROGRAM — ANALYTICS REPORT                    ║
║   Customer Churn Prediction & Retention Strategy                 ║
╚══════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1: EXECUTIVE SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This analysis of {total:,} loyalty program members across 2017–2018
reveals a program with a growing retention challenge. The overall
churn rate of {churn_rate:.1f}% masks a more urgent story: {high_risk:,} members
currently classified as HIGH RISK represent ${rev_at_risk/1e6:.1f}M in
Customer Lifetime Value — revenue the airline stands to lose without
targeted intervention.

KEY BUSINESS FINDINGS:
• 50% of churners leave within 8 months of joining
• The "Silent High Value" segment has a 49% churn rate — 4× the average
• Flight activity in the last 3 months is the single strongest churn predictor
• Cancellations accelerated 15× from 2013 (43) to 2018 (645)
• Gender, salary, and education have near-zero predictive power for churn

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2: DATA OVERVIEW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Dataset:         Customer Loyalty History + Flight Activity
Members:         {total:,} unique customers
Period:          January 2017 – December 2018 (24 months)
Features built:  61 features (29 used in model)

Data quality issues resolved:
  • 20 negative salary values → nullified
  • 3,871 duplicate flight rows → deduplicated
  • 4,258 missing salary values → median imputed + flag created
  • Structural nulls in cancellation columns → correctly labeled as active

Churn definition: Binary (1 = Cancellation Year not null)
Class balance: 87.7% active / 12.3% churned
Handled via: SMOTE oversampling on training set

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 3: EDA — KEY INSIGHTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEMOGRAPHIC PROFILE:
  • Tier split: Star 45.6% | Nova 33.9% | Aurora 20.5%
  • Education: 62.5% hold Bachelor degree
  • Marital: 58.2% married | 26.8% single | 15.0% divorced
  • Gender: ~50/50 split across all tiers

CHURN DRIVERS (from EDA):
  Feature                Correlation with Churn
  ──────────────────     ──────────────────────
  activity_rate          -0.5009 (strongest)
  total_flights_all      -0.4517
  total_distance_all     -0.4362
  flights_last3m         -0.3779
  total_points_earned    -0.3776
  tenure_months          -0.3017
  CLV                    -0.0078 (very weak!)
  Salary                 -0.0007 (irrelevant)

INSIGHT: CLV does NOT predict churn. Behavioral engagement does.
High-CLV customers who stop flying are just as likely to churn as low-CLV ones.

SEASONALITY:
  • Peak travel: June–August + December
  • Most cancellations: November (212) and December (213)
  • Year-over-year trend: cancellations growing every year

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 4: CHURN MODEL PERFORMANCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{model_results.to_string(index=False)}

CHAMPION MODEL: Random Forest (ROC AUC: 0.9762)
  • Best balance of precision and recall
  • 96.4% accuracy on held-out test set
  • Catches 87.9% of actual churners (recall)

RUNNER-UP: XGBoost (ROC AUC: 0.9734)
  • Slightly better precision (85.8% vs 83.8%)
  • Used for scoring all customers (probability output)
  • SHAP values computed for interpretability

TOP 10 CHURN DRIVERS (XGBoost Feature Importance):
  1. flights_last3m         49.5%  ← Most critical signal
  2. flights_last6m         12.8%
  3. is_promo_member         5.9%
  4. tenure_months           3.8%
  5. max_flights_single_month 3.2%
  6. active_months           2.8%
  7. activity_rate           2.0%
  8. flights_2018            1.8%
  9. flights_2017            1.4%
  10. flight_trend_pct        1.4%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 5: CUSTOMER SEGMENTATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{master.groupby('segment').agg(
    Members=('Loyalty Number','count'),
    Avg_CLV=('CLV','mean'),
    Churn_Rate=('churn','mean'),
    Avg_Activity=('activity_rate','mean'),
    CLV_Share=('CLV','sum')
).assign(
    Churn_Rate=lambda d: (d.Churn_Rate*100).round(1),
    Avg_CLV=lambda d: d.Avg_CLV.round(0),
    Avg_Activity=lambda d: (d.Avg_Activity*100).round(1),
    CLV_Share=lambda d: (d.CLV_Share/master['CLV'].sum()*100).round(1)
).sort_values('CLV_Share', ascending=False).to_string()}

SEGMENT DESCRIPTIONS:
  VIP Loyalist (51.8%)     — Long tenure, high activity, 2% churn. The backbone.
  Silent High Value (18.9%) — High CLV, almost zero activity. 49% churn. URGENT.
  Growth Potential (6.0%)  — Highest avg CLV ($27K). Future VIPs. Invest now.
  Reward Hunter (19.0%)    — Active, lower CLV, points-motivated.
  Dormant At-Risk (4.2%)   — Short tenure, activity dropping. Win-back needed.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 6: RETENTION ENGINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Priority breakdown:
{pd.cut(master['retention_priority'],bins=[0,25,50,75,100],
        labels=['Low','Medium','High','Critical']).value_counts().to_string()}

Revenue at risk from High Risk members: ${rev_at_risk/1e6:.1f}M
  → At 30% save rate: ${rev_at_risk*0.3/1e6:.1f}M recoverable CLV
  → Estimated intervention cost: $2.1M
  → ROI: {rev_at_risk*0.3/2_100_000:.1f}×

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 7: EXECUTIVE RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FOR THE CFO:
  ①  Allocate $2.1M emergency retention budget
      Impact:   Recover ~$5M CLV from high-risk members (2.4× ROI)
      Cost:     $2.1M campaign + offers
      Risk:     Low — targeted at verified high-probability churners
      Timeline: Q1 2019 launch

  ②  Restructure tier incentives around CLV quartiles, not flight counts
      Impact:   Properly reward true high-value customers; reduce reward leakage
      Cost:     Program redesign ($300K–500K)
      Risk:     Medium — requires loyalty program T&C changes
      Timeline: 6–9 months

  ③  Invest 15% of marketing budget in months 1–8 onboarding
      Impact:   Estimated 18–25% reduction in early churn
      Cost:     Reallocation of existing budget, not incremental spend
      Risk:     Low
      Timeline: Immediate reallocation for next enrollment cohort

FOR THE CMO:
  ①  Launch "Silent High Value" reactivation campaign
      Impact:   {len(silent_hv):,} members, ${silent_hv['CLV'].sum()/1e6:.1f}M CLV at stake
      Offer:    Personal call + route-specific bonus miles
      Channel:  1-to-1 outreach, NOT mass email
      Timeline: 30 days

  ②  Create "Month 6 Milestone" retention moment
      Impact:   Addresses the median churn point (month 8)
      Offer:    Personalized milestone badge + 1,000 bonus miles + upgrade voucher
      Channel:  Email + in-app push
      Timeline: Automate into onboarding sequence

  ③  Time promotions to counter seasonal cancellation spike
      Finding:  Cancellations peak Nov–Dec (212–213/month)
      Action:   Launch October "loyalty thank you" campaign pre-emptively
      Offer:    Double points November–December
      Timeline: October campaign launch

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 8: PRESENTATION STRUCTURE (10 SLIDES)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SLIDE 1: Title — "Saving $16.6M: An AI-Powered Retention Strategy"
SLIDE 2: The Problem — Churn acceleration 2013→2018 (15× increase)
SLIDE 3: Data & Methodology — Pipeline overview, 61 features, 3 models
SLIDE 4: EDA Insight — The 8-month churn cliff (months_to_churn)
SLIDE 5: Model Results — Comparison table, ROC curves, AUC 0.97
SLIDE 6: What Drives Churn — SHAP chart, top 10 features
SLIDE 7: Customer Segments — 5 segments, CLV share, churn rates
SLIDE 8: The Silent High Value Crisis — $24M CLV, 49% churn rate
SLIDE 9: Retention Engine — Priority scores, WHO/WHEN/WHY/WHAT
SLIDE 10: Executive Action Plan — CFO + CMO recommendations, ROI

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESUME-WORTHY PROJECT DESCRIPTION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Built an end-to-end customer analytics platform for an airline loyalty
program (16,737 members, 389K flight records). Engineered 61 behavioral,
engagement, and temporal features. Developed churn prediction models
(Logistic Regression, Random Forest, XGBoost) achieving ROC AUC of 0.976,
identifying $16.6M in at-risk customer lifetime value. Applied K-Means
clustering and RFM analysis to segment customers into 5 actionable groups.
Built a Smart Retention Engine generating personalized, priority-scored
interventions for every customer. Delivered a 4-page Streamlit dashboard
for marketing leadership with live filters and downloadable action queues.
Produced CFO/CMO-ready executive recommendations with quantified ROI.
"""

try:
    print(report)
except UnicodeEncodeError:
    print("[OK] Executive report generated successfully")

with open("outputs/reports/Executive_Report.txt","w") as f:
    f.write(report)
print("\n[ok] Report saved to outputs/reports/Executive_Report.txt")
