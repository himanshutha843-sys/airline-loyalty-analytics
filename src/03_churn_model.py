# ============================================================
# 03_CHURN_MODEL.PY
# Churn Prediction: Logistic Regression + Random Forest + XGBoost
# SHAP interpretation + Feature Importance
# ============================================================

import pandas as pd, numpy as np, matplotlib, os, warnings, joblib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing     import StandardScaler
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier
from sklearn.metrics           import (accuracy_score, precision_score, recall_score,
                                       f1_score, roc_auc_score, confusion_matrix,
                                       RocCurveDisplay, classification_report)
from sklearn.pipeline          import Pipeline
from sklearn.inspection        import permutation_importance
from imblearn.over_sampling    import SMOTE
from xgboost                   import XGBClassifier
import shap

os.makedirs("models",        exist_ok=True)
os.makedirs("outputs/charts",exist_ok=True)

plt.rcParams["figure.dpi"]        = 130
plt.rcParams["axes.spines.top"]   = False
plt.rcParams["axes.spines.right"] = False
sns.set_theme(style="whitegrid", font_scale=1.05)

master = pd.read_csv("data/processed/master_clean.csv")

# ============================================================
# CHURN DEFINITION — documented decision
# ============================================================
# Primary: Cancellation recorded (Cancellation Year not null)
# churn=1 → confirmed cancellation
# churn=0 → active as of Dec 2018
# No data leakage: we use only features available BEFORE
# the end of the observation window (Dec 2018)
# ============================================================

FEATURES = [
    # Behavioral — flight activity
    "total_flights_all", "total_distance_all",
    "avg_flights_per_month", "active_months",
    "max_flights_single_month",
    "flights_last6m", "flights_last3m",
    "flights_2017", "flights_2018",
    "flight_trend", "flight_trend_pct", "recency_drop",
    # Loyalty engagement
    "total_points_earned", "total_points_redeemed",
    "total_dollar_redeemed", "redemption_ratio",
    "points_burn_rate", "activity_rate",
    # Customer value
    "CLV", "log_CLV",
    "log_total_points_earned", "log_total_flights_all",
    # Demographics / loyalty profile
    "tenure_months", "tier_encoded", "edu_encoded",
    "gender_encoded", "is_promo_member", "salary_known",
    "Salary",
]

TARGET = "churn"

X = master[FEATURES].copy()
y = master[TARGET].copy()

# Fill any remaining NaNs with 0 (edge cases)
X = X.fillna(0)

print(f"Feature matrix: {X.shape}")
print(f"Churn rate:     {y.mean()*100:.1f}%")
print(f"Class balance:  {y.value_counts().to_dict()}")

# ── Train / test split — stratified ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")
print(f"Train churn rate: {y_train.mean()*100:.1f}%")
print(f"Test  churn rate: {y_test.mean()*100:.1f}%")

# ── Handle class imbalance with SMOTE ───────────────────────
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"\nAfter SMOTE — Train: {X_train_sm.shape} | Balance: {pd.Series(y_train_sm).value_counts().to_dict()}")

# ── Scaler for Logistic Regression ──────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# ============================================================
# MODEL 1: Logistic Regression (Baseline)
# ============================================================
print("\n" + "="*55)
print("MODEL 1: LOGISTIC REGRESSION")
print("="*55)

lr = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
lr.fit(X_train_sc, y_train_sm)

y_pred_lr  = lr.predict(X_test_sc)
y_prob_lr  = lr.predict_proba(X_test_sc)[:,1]

print(f"Accuracy:  {accuracy_score(y_test,y_pred_lr):.4f}")
print(f"Precision: {precision_score(y_test,y_pred_lr):.4f}")
print(f"Recall:    {recall_score(y_test,y_pred_lr):.4f}")
print(f"F1 Score:  {f1_score(y_test,y_pred_lr):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_test,y_prob_lr):.4f}")
print("\nClassification Report:")
print(classification_report(y_test,y_pred_lr))

# ============================================================
# MODEL 2: Random Forest
# ============================================================
print("\n" + "="*55)
print("MODEL 2: RANDOM FOREST")
print("="*55)

rf = RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train_sm, y_train_sm)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:,1]

print(f"Accuracy:  {accuracy_score(y_test,y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test,y_pred_rf):.4f}")
print(f"Recall:    {recall_score(y_test,y_pred_rf):.4f}")
print(f"F1 Score:  {f1_score(y_test,y_pred_rf):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_test,y_prob_rf):.4f}")
print("\nClassification Report:")
print(classification_report(y_test,y_pred_rf))

# ============================================================
# MODEL 3: XGBoost (Advanced)
# ============================================================
print("\n" + "="*55)
print("MODEL 3: XGBOOST")
print("="*55)

scale_pos = (y_train_sm==0).sum() / (y_train_sm==1).sum()

xgb = XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric="auc", random_state=42,
    use_label_encoder=False, verbosity=0)
xgb.fit(X_train_sm, y_train_sm,
        eval_set=[(X_test, y_test)], verbose=False)

y_pred_xgb = xgb.predict(X_test)
y_prob_xgb = xgb.predict_proba(X_test)[:,1]

print(f"Accuracy:  {accuracy_score(y_test,y_pred_xgb):.4f}")
print(f"Precision: {precision_score(y_test,y_pred_xgb):.4f}")
print(f"Recall:    {recall_score(y_test,y_pred_xgb):.4f}")
print(f"F1 Score:  {f1_score(y_test,y_pred_xgb):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_test,y_prob_xgb):.4f}")
print("\nClassification Report:")
print(classification_report(y_test,y_pred_xgb))

# ============================================================
# MODEL COMPARISON TABLE
# ============================================================
results = pd.DataFrame({
    "Model":     ["Logistic Regression","Random Forest","XGBoost"],
    "Accuracy":  [accuracy_score(y_test,y_pred_lr), accuracy_score(y_test,y_pred_rf), accuracy_score(y_test,y_pred_xgb)],
    "Precision": [precision_score(y_test,y_pred_lr),precision_score(y_test,y_pred_rf),precision_score(y_test,y_pred_xgb)],
    "Recall":    [recall_score(y_test,y_pred_lr),   recall_score(y_test,y_pred_rf),   recall_score(y_test,y_pred_xgb)],
    "F1":        [f1_score(y_test,y_pred_lr),       f1_score(y_test,y_pred_rf),       f1_score(y_test,y_pred_xgb)],
    "ROC_AUC":   [roc_auc_score(y_test,y_prob_lr),  roc_auc_score(y_test,y_prob_rf),  roc_auc_score(y_test,y_prob_xgb)],
}).round(4)
print("\n=== MODEL COMPARISON ===")
print(results.to_string(index=False))
results.to_csv("outputs/model_comparison.csv", index=False)

# ============================================================
# CHARTS: ROC Curves + Confusion Matrices + Feature Importance
# ============================================================

# ROC Curves
fig, axes = plt.subplots(1,3,figsize=(16,5))
fig.suptitle("Model Evaluation — ROC Curves & Confusion Matrices",fontsize=13,fontweight="bold")

for ax, (name, y_prob, y_pred) in zip(
    axes,
    [("Logistic Regression",y_prob_lr,y_pred_lr),
     ("Random Forest",      y_prob_rf,y_pred_rf),
     ("XGBoost",            y_prob_xgb,y_pred_xgb)]):
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name=name, color="#185FA5")
    ax.plot([0,1],[0,1],"k--",linewidth=0.8)
    auc = roc_auc_score(y_test, y_prob)
    ax.set_title(f"{name}\nAUC = {auc:.4f}",fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/charts/Model_ROC_Curves.png",bbox_inches="tight")
plt.close()
print("[ok] ROC curves saved")

# Confusion matrices
fig, axes = plt.subplots(1,3,figsize=(14,4))
fig.suptitle("Confusion Matrices",fontsize=13,fontweight="bold")
for ax, (name, y_pred) in zip(
    axes,
    [("Logistic Regression",y_pred_lr),
     ("Random Forest",      y_pred_rf),
     ("XGBoost",            y_pred_xgb)]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm,annot=True,fmt=",",cmap="Blues",ax=ax,
                xticklabels=["Active","Churned"],yticklabels=["Active","Churned"])
    ax.set_title(name,fontweight="bold")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")

plt.tight_layout()
plt.savefig("outputs/charts/Model_ConfusionMatrices.png",bbox_inches="tight")
plt.close()
print(" [ok] Confusion matrices saved")

# ============================================================
# FEATURE IMPORTANCE — XGBoost
# ============================================================
fi = pd.DataFrame({"Feature":FEATURES,"Importance":xgb.feature_importances_})
fi = fi.sort_values("Importance",ascending=False).head(20)

fig, ax = plt.subplots(figsize=(10,8))
bars = ax.barh(fi["Feature"][::-1], fi["Importance"][::-1],
               color=plt.cm.RdYlGn(np.linspace(0.3,0.9,20)))
ax.set_title("XGBoost — Top 20 Feature Importances",fontweight="bold",fontsize=13)
ax.set_xlabel("Importance Score")
for bar, val in zip(bars, fi["Importance"][::-1]):
    ax.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig("outputs/charts/Model_FeatureImportance.png",bbox_inches="tight")
plt.close()
print(" [ok] Feature importance saved")
print("\nTop 10 features:")
print(fi.head(10).to_string(index=False))

# ============================================================
# SHAP VALUES — XGBoost
# ============================================================
print("\nComputing SHAP values...")
explainer   = shap.TreeExplainer(xgb)
shap_values = explainer.shap_values(X_test)

fig, ax = plt.subplots(figsize=(10,8))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES,
                  show=False, plot_size=None)
plt.title("SHAP Summary Plot — XGBoost Churn Model",fontweight="bold",fontsize=13)
plt.tight_layout()
plt.savefig("outputs/charts/Model_SHAP_Summary.png",bbox_inches="tight")
plt.close()
print("[ok] SHAP summary saved")

# SHAP bar plot
fig, ax = plt.subplots(figsize=(10,8))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES,
                  plot_type="bar", show=False)
plt.title("SHAP Feature Importance (Mean |SHAP|)",fontweight="bold",fontsize=13)
plt.tight_layout()
plt.savefig("outputs/charts/Model_SHAP_Bar.png",bbox_inches="tight")
plt.close()
print("[ok] SHAP bar saved")

# ============================================================
# CHURN PROBABILITY SCORES → save to master
# ============================================================
master_scored = pd.read_csv("data/processed/master_clean.csv")
X_full = master_scored[FEATURES].fillna(0)
master_scored["churn_probability"] = xgb.predict_proba(X_full)[:,1]
master_scored["churn_risk_tier"]   = pd.cut(
    master_scored["churn_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk","Medium Risk","High Risk"])

print("\nChurn risk distribution:")
print(master_scored["churn_risk_tier"].value_counts())
print(f"\nAvg churn probability by tier:")
print(master_scored.groupby("Loyalty Card")["churn_probability"].mean().round(3))

master_scored.to_csv("data/processed/master_scored.csv", index=False)

# Save models
joblib.dump(xgb,    "models/xgboost_churn.pkl")
joblib.dump(rf,     "models/random_forest_churn.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("\n[ok] Models saved to models/")
print("[ok] Scored master saved to data/processed/master_scored.csv")
print("\n[ok] CHURN MODELING COMPLETE")
