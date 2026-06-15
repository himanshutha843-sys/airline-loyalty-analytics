# ============================================================
# 04_SEGMENTATION.PY
# RFM Analysis + K-Means Clustering + Business Rule Segments
# + Smart Retention Engine
# ============================================================

import pandas as pd, numpy as np, matplotlib, os, warnings, joblib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster       import KMeans
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

plt.rcParams["figure.dpi"]        = 130
plt.rcParams["axes.spines.top"]   = False
plt.rcParams["axes.spines.right"] = False
sns.set_theme(style="whitegrid", font_scale=1.05)

master = pd.read_csv("data/processed/master_scored.csv")
print(f"Loaded: {master.shape}")

# ============================================================
# PART 1 — RFM ANALYSIS
# R = Recency    (flights in last 3 months — higher = more recent)
# F = Frequency  (total flights all time)
# M = Monetary   (CLV)
# ============================================================
print("\n=== RFM ANALYSIS ===")

rfm = master[["Loyalty Number","Loyalty Card","CLV",
              "total_flights_all","flights_last3m",
              "churn","churn_probability","tenure_months"]].copy()

rfm["R"] = rfm["flights_last3m"]          # Recency proxy
rfm["F"] = rfm["total_flights_all"]       # Frequency
rfm["M"] = rfm["CLV"]                     # Monetary

# Score each dimension 1–5 (5 = best)
rfm["R_score"] = pd.qcut(rfm["R"].rank(method="first"), q=5, labels=[1,2,3,4,5]).astype(int)
rfm["F_score"] = pd.qcut(rfm["F"].rank(method="first"), q=5, labels=[1,2,3,4,5]).astype(int)
rfm["M_score"] = pd.qcut(rfm["M"].rank(method="first"), q=5, labels=[1,2,3,4,5]).astype(int)

rfm["RFM_score"]   = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
rfm["RFM_segment"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)

print(f"RFM score range: {rfm['RFM_score'].min()} – {rfm['RFM_score'].max()}")
print(f"\nRFM score distribution:")
print(rfm["RFM_score"].value_counts().sort_index().to_string())

# ============================================================
# PART 2 — K-MEANS CLUSTERING
# ============================================================
print("\n=== K-MEANS CLUSTERING ===")

cluster_features = [
    "total_flights_all", "CLV", "activity_rate",
    "tenure_months", "total_points_earned",
    "redemption_ratio", "flights_last6m",
    "flight_trend", "avg_flights_per_month"
]

X_cluster = master[cluster_features].fillna(0).copy()
scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X_cluster)

# Elbow method
inertias = []
K_range  = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Elbow plot
fig, ax = plt.subplots(figsize=(8,4))
ax.plot(list(K_range), inertias, "o-", color="#185FA5", linewidth=2, markersize=7)
ax.axvline(5, color="#D85A30", linestyle="--", linewidth=1.5, label="Chosen K=5")
ax.set_title("K-Means Elbow Method", fontweight="bold")
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/charts/Segmentation_Elbow.png", bbox_inches="tight")
plt.close()
print("[ok] Elbow chart saved")

# Final K-Means with K=5
km5 = KMeans(n_clusters=5, random_state=42, n_init=20)
master["cluster"] = km5.fit_predict(X_scaled)

# Cluster profiles
cluster_profile = master.groupby("cluster").agg(
    count          = ("Loyalty Number",      "count"),
    avg_clv        = ("CLV",                 "mean"),
    avg_flights    = ("total_flights_all",   "mean"),
    avg_activity   = ("activity_rate",       "mean"),
    avg_tenure     = ("tenure_months",       "mean"),
    avg_points     = ("total_points_earned", "mean"),
    avg_redemption = ("redemption_ratio",    "mean"),
    churn_rate     = ("churn",               "mean"),
    avg_churn_prob = ("churn_probability",   "mean"),
).round(2)

print("\nCluster profiles:")
print(cluster_profile.to_string())

# ============================================================
# PART 3 — NAME CLUSTERS → BUSINESS SEGMENTS
# Logic: rank by avg_clv + avg_activity + churn_rate
# ============================================================

# Map clusters to business names based on profile
# Sort clusters by CLV desc to assign names
cp = cluster_profile.copy()
cp["value_rank"]    = cp["avg_clv"].rank(ascending=False)
cp["activity_rank"] = cp["avg_activity"].rank(ascending=False)
cp["churn_rank"]    = cp["churn_rate"].rank(ascending=False)  # high churn = high rank

def assign_segment_name(row):
    # High value + High activity + Low churn = VIP Loyalists
    if row["value_rank"] <= 2 and row["activity_rank"] <= 2 and row["churn_rank"] >= 4:
        return "VIP Loyalist"
    # High value + Low activity + Low churn = Silent High Value
    elif row["value_rank"] <= 2 and row["activity_rank"] >= 3:
        return "Silent High Value"
    # Low churn + Medium value = Growth Potential
    elif row["churn_rank"] >= 3 and row["value_rank"] >= 3 and row["activity_rank"] <= 3:
        return "Growth Potential"
    # High activity + Low value = Reward Hunter
    elif row["activity_rank"] <= 2 and row["value_rank"] >= 3:
        return "Reward Hunter"
    # High churn + Low activity = Dormant At-Risk
    else:
        return "Dormant At-Risk"

cp["segment_name"] = cp.apply(assign_segment_name, axis=1)

# Ensure unique names — if duplicates, use fallback labels
if cp["segment_name"].nunique() < 5:
    fallback = ["VIP Loyalist","Silent High Value","Growth Potential",
                "Reward Hunter","Dormant At-Risk"]
    cp["segment_name"] = fallback

print("\nCluster to Segment mapping:")
print(cp[["count","avg_clv","avg_activity","churn_rate","segment_name"]].to_string())

cluster_name_map = cp["segment_name"].to_dict()
master["segment"] = master["cluster"].map(cluster_name_map)

print("\nSegment distribution:")
print(master["segment"].value_counts())

# ============================================================
# PART 4 — BUSINESS RULE SEGMENTATION (complementary)
# ============================================================
def business_segment(row):
    if row["tier_encoded"] == 3 and row["activity_rate"] >= 0.5 and row["churn_probability"] < 0.2:
        return "VIP Loyalist"
    elif row["CLV"] >= master["CLV"].quantile(0.8) and row["activity_rate"] < 0.3:
        return "Silent High Value"
    elif row["churn_probability"] >= 0.6:
        return "Dormant At-Risk"
    elif row["activity_rate"] >= 0.5 and row["total_points_redeemed"] > 0 and row["CLV"] < master["CLV"].quantile(0.5):
        return "Reward Hunter"
    elif row["tenure_months"] <= 18 and row["activity_rate"] >= 0.3:
        return "Growth Potential"
    elif row["churn_probability"] >= 0.3:
        return "At-Risk"
    else:
        return "Stable Member"

master["biz_segment"] = master.apply(business_segment, axis=1)
print("\nBusiness rule segment distribution:")
print(master["biz_segment"].value_counts())

# ============================================================
# PART 5 — RETENTION ENGINE
# WHO / WHEN / WHY / WHAT
# ============================================================

def retention_action(row):
    p = row["churn_probability"]
    seg = row["segment"]
    tier = row["Loyalty Card"]
    clv  = row["CLV"]
    med_clv = 5780

    # Priority score (0–100)
    priority = round(min(100, p * 60 + (clv / master["CLV"].max()) * 25
                         + (1 - row["activity_rate"]) * 15), 1)

    if p >= 0.6:
        if clv >= med_clv:
            action  = "Urgent win-back: 5,000 bonus miles + free upgrade voucher"
            channel = "Personal call + email"
            timing  = "Immediate (within 48 hours)"
        else:
            action  = "Win-back campaign: 2,000 bonus miles + 20% discount on next booking"
            channel = "Email + push notification"
            timing  = "Within 1 week"
    elif p >= 0.3:
        if tier == "Aurora":
            action  = "Tier extension: extend Aurora status by 6 months + companion fare"
            channel = "Dedicated account manager email"
            timing  = "Within 2 weeks"
        elif tier == "Nova":
            action  = "Upgrade incentive: earn double points next 3 flights"
            channel = "Email + in-app message"
            timing  = "Within 2 weeks"
        else:
            action  = "Engagement offer: bonus miles on next 2 flights"
            channel = "Email"
            timing  = "Within 1 month"
    elif p < 0.3 and clv >= master["CLV"].quantile(0.8):
        action  = "VIP recognition: personalized anniversary reward + early boarding"
        channel = "Personalized letter + email"
        timing  = "On enrollment anniversary"
    else:
        action  = "Loyalty newsletter + seasonal promotion"
        channel = "Email"
        timing  = "Monthly"

    return pd.Series({"retention_priority": priority,
                      "recommended_action":  action,
                      "action_channel":      channel,
                      "action_timing":       timing})

print("\nBuilding retention engine...")
retention = master.apply(retention_action, axis=1)
master = pd.concat([master, retention], axis=1)

print("Retention priority distribution:")
print(pd.cut(master["retention_priority"],
             bins=[0,25,50,75,100],
             labels=["Low","Medium","High","Critical"]).value_counts())

# ============================================================
# PART 6 — SEGMENT VISUALIZATIONS
# ============================================================

SEGMENT_COLORS = {
    "VIP Loyalist":       "#BA7517",
    "Silent High Value":  "#185FA5",
    "Growth Potential":   "#1D9E75",
    "Reward Hunter":      "#9B59B6",
    "Dormant At-Risk":    "#D85A30",
}

fig, axes = plt.subplots(2,3,figsize=(17,10))
fig.suptitle("Customer Segmentation Analysis", fontsize=14, fontweight="bold")

# S1: Segment size
ax = axes[0,0]
seg_counts = master["segment"].value_counts()
colors = [SEGMENT_COLORS.get(s,"#888780") for s in seg_counts.index]
bars = ax.bar(seg_counts.index, seg_counts.values, color=colors, width=0.6)
for b,v in zip(bars,seg_counts.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+30,
            f"{v:,}\n({v/len(master)*100:.1f}%)", ha="center", fontsize=8)
ax.set_title("Segment Size", fontweight="bold")
ax.set_ylabel("Customers")
ax.tick_params(axis="x", rotation=20, labelsize=8)
ax.set_ylim(0, seg_counts.max()*1.3)

# S2: Avg CLV by segment
ax = axes[0,1]
clv_seg = master.groupby("segment")["CLV"].mean().sort_values(ascending=True)
colors2 = [SEGMENT_COLORS.get(s,"#888780") for s in clv_seg.index]
ax.barh(clv_seg.index, clv_seg.values, color=colors2)
for i,v in enumerate(clv_seg.values):
    ax.text(v+50,i,f"${v:,.0f}",va="center",fontsize=9)
ax.set_title("Avg CLV by Segment", fontweight="bold")
ax.set_xlabel("CLV ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

# S3: Churn probability by segment
ax = axes[0,2]
chp_seg = master.groupby("segment")["churn_probability"].mean().sort_values(ascending=True)
colors3 = [SEGMENT_COLORS.get(s,"#888780") for s in chp_seg.index]
ax.barh(chp_seg.index, chp_seg.values*100, color=colors3)
ax.axvline(master["churn_probability"].mean()*100,color="black",linestyle="--",linewidth=1)
for i,v in enumerate(chp_seg.values):
    ax.text(v*100+0.3,i,f"{v*100:.1f}%",va="center",fontsize=9)
ax.set_title("Avg Churn Probability by Segment", fontweight="bold")
ax.set_xlabel("Churn Probability (%)")

# S4: CLV vs Activity scatter by segment
ax = axes[1,0]
sample = master.sample(min(4000,len(master)),random_state=42)
for seg, color in SEGMENT_COLORS.items():
    sub = sample[sample["segment"]==seg]
    ax.scatter(sub["activity_rate"], sub["CLV"], alpha=0.4,
               color=color, label=seg, s=18)
ax.set_title("Activity Rate vs CLV by Segment", fontweight="bold")
ax.set_xlabel("Activity Rate"); ax.set_ylabel("CLV ($)")
ax.legend(fontsize=7, loc="upper left")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

# S5: PCA 2D cluster visualization
ax = axes[1,1]
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
for seg, color in SEGMENT_COLORS.items():
    idx = master["segment"]==seg
    ax.scatter(X_pca[idx,0], X_pca[idx,1], alpha=0.3,
               color=color, label=seg, s=10)
ax.set_title(f"PCA Cluster View\n(Var explained: {pca.explained_variance_ratio_.sum()*100:.1f}%)",
             fontweight="bold")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.legend(fontsize=7)

# S6: Retention priority heatmap by segment + tier
ax = axes[1,2]
pivot = master.groupby(["segment","Loyalty Card"])["retention_priority"].mean().unstack(fill_value=0)
pivot = pivot.reindex(columns=["Star","Nova","Aurora"])
sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", annot=True, fmt=".0f",
            linewidths=0.5, cbar_kws={"label":"Retention Priority"})
ax.set_title("Retention Priority: Segment × Tier", fontweight="bold")
ax.set_xlabel("Tier"); ax.set_ylabel("")
ax.tick_params(axis="y", rotation=0, labelsize=8)

plt.tight_layout()
plt.savefig("outputs/charts/Segmentation_Overview.png", bbox_inches="tight")
plt.close()
print("[ok] Segmentation overview saved")

# ============================================================
# SEGMENT SUMMARY TABLE
# ============================================================
seg_summary = master.groupby("segment").agg(
    customers          = ("Loyalty Number",      "count"),
    avg_clv            = ("CLV",                 "mean"),
    avg_flights        = ("total_flights_all",   "mean"),
    avg_activity_rate  = ("activity_rate",       "mean"),
    avg_tenure_months  = ("tenure_months",       "mean"),
    churn_rate_actual  = ("churn",               "mean"),
    avg_churn_prob     = ("churn_probability",   "mean"),
    avg_priority       = ("retention_priority",  "mean"),
    total_clv          = ("CLV",                 "sum"),
).round(2)

seg_summary["clv_share_pct"] = (seg_summary["total_clv"] / seg_summary["total_clv"].sum() * 100).round(1)
seg_summary = seg_summary.sort_values("total_clv", ascending=False)

print("\n=== SEGMENT SUMMARY ===")
print(seg_summary.to_string())

seg_summary.to_csv("outputs/segment_summary.csv")

# ============================================================
# REVENUE AT RISK
# ============================================================
high_risk = master[master["churn_risk_tier"]=="High Risk"]
revenue_at_risk = high_risk["CLV"].sum()
customers_at_risk = len(high_risk)

print(f"\n=== REVENUE AT RISK ===")
print(f"High-risk customers:   {customers_at_risk:,}")
print(f"Total CLV at risk:     ${revenue_at_risk:,.0f}")
print(f"Avg CLV per at-risk:   ${revenue_at_risk/customers_at_risk:,.0f}")

# Save final enriched master
master.to_csv("data/processed/master_final.csv", index=False)
print("\n[ok] master_final.csv saved")

# ============================================================
# RETENTION ACTION PLAN — Top 20 priority customers
# ============================================================
top_priority = (master.sort_values("retention_priority", ascending=False)
                      .head(20)[["Loyalty Number","Loyalty Card","segment",
                                 "CLV","churn_probability","retention_priority",
                                 "recommended_action","action_timing"]])
top_priority.to_csv("outputs/top20_retention_actions.csv", index=False)
print("\nTop 20 priority customers:")
print(top_priority[["Loyalty Number","Loyalty Card","CLV",
                    "churn_probability","retention_priority",
                    "recommended_action"]].to_string(index=False))

print("\n[ok] SEGMENTATION & RETENTION ENGINE COMPLETE")
