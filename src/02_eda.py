# ============================================================
# 02_EDA.PY — Full Exploratory Data Analysis
# ============================================================
import pandas as pd, numpy as np, matplotlib, os, warnings
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
warnings.filterwarnings("ignore")

os.makedirs("outputs/charts", exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.dpi"]      = 130
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

PALETTE     = {"Active":"#1D9E75","Churned":"#D85A30"}
TIER_COLORS = {"Star":"#888780","Nova":"#378ADD","Aurora":"#BA7517"}

master  = pd.read_csv("data/processed/master_clean.csv")
flights = pd.read_csv("data/processed/flights_clean.csv")
master["churn_label"] = master["churn"].map({0:"Active",1:"Churned"})

# ============================================================
# BLOCK A — Demographics
# ============================================================
fig, axes = plt.subplots(2,3,figsize=(16,9))
fig.suptitle("Block A — Customer Demographic Profile",fontsize=14,fontweight="bold")

ax=axes[0,0]
tc=master["Loyalty Card"].value_counts()[["Star","Nova","Aurora"]]
bars=ax.bar(tc.index,tc.values,color=[TIER_COLORS[t] for t in tc.index],width=0.5)
for b,v in zip(bars,tc.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+80,f"{v:,}\n({v/len(master)*100:.1f}%)",ha="center",fontsize=9)
ax.set_title("Tier Distribution",fontweight="bold"); ax.set_ylabel("Customers"); ax.set_ylim(0,tc.max()*1.25)

ax=axes[0,1]
gt=master.groupby(["Loyalty Card","Gender"]).size().unstack(fill_value=0).loc[["Star","Nova","Aurora"]]
gt.plot(kind="bar",ax=ax,color=["#D4537E","#378ADD"],width=0.6,edgecolor="none")
ax.set_title("Gender by Tier",fontweight="bold"); ax.set_xlabel(""); ax.tick_params(axis="x",rotation=0); ax.legend(fontsize=9)

ax=axes[0,2]
edu_order=["High School or Below","College","Bachelor","Master","Doctor"]
ec=master["Education"].value_counts().reindex(edu_order)
ax.barh(edu_order,ec.values,color=["#D3D1C7","#B4B2A9","#378ADD","#185FA5","#0C447C"])
for i,v in enumerate(ec.values): ax.text(v+50,i,f"{v:,}",va="center",fontsize=9)
ax.set_title("Education Level",fontweight="bold"); ax.set_xlabel("Customers")

ax=axes[1,0]
ms=master["Marital Status"].value_counts()
ax.pie(ms.values,labels=ms.index,autopct="%1.1f%%",colors=["#378ADD","#1D9E75","#D85A30"],
       startangle=90,pctdistance=0.75,wedgeprops=dict(width=0.5))
ax.set_title("Marital Status",fontweight="bold")

ax=axes[1,1]
for tier in ["Star","Nova","Aurora"]:
    ax.hist(master[master["Loyalty Card"]==tier]["CLV"],bins=40,alpha=0.6,label=tier,
            color=TIER_COLORS[tier],edgecolor="none")
ax.axvline(master["CLV"].median(),color="black",linestyle="--",linewidth=1,
           label=f"Median ${master['CLV'].median():,.0f}")
ax.set_title("CLV Distribution by Tier",fontweight="bold"); ax.set_xlabel("CLV ($)"); ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

ax=axes[1,2]
for tier in ["Star","Nova","Aurora"]:
    ax.hist(master[master["Loyalty Card"]==tier]["Salary"],bins=40,alpha=0.6,label=tier,
            color=TIER_COLORS[tier],edgecolor="none")
ax.set_title("Salary Distribution by Tier",fontweight="bold"); ax.set_xlabel("Annual Salary ($)"); ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

plt.tight_layout(); plt.savefig("outputs/charts/BlockA_Demographics.png",bbox_inches="tight"); plt.close()
print("[ok] BlockA saved")

# ============================================================
# BLOCK B — Churners vs Active
# ============================================================
print("\n=== BLOCK B STATS ===")
churn_by_tier=(master.groupby("Loyalty Card")["churn"].mean()*100).reindex(["Star","Nova","Aurora"])
print("Churn rate by tier:\n",churn_by_tier.round(2))
print("\nCLV by churn:\n",master.groupby("churn_label")["CLV"].agg(["mean","median"]).round(0))
print("\nActivity rate by churn:\n",master.groupby("churn_label")["activity_rate"].agg(["mean","median"]).round(4))
print("\nRedemption ratio by churn:\n",master.groupby("churn_label")["redemption_ratio"].agg(["mean","median"]).round(4))
print("\nTotal flights by churn:\n",master.groupby("churn_label")["total_flights_all"].agg(["mean","median"]).round(1))
print("\nChurn by education:\n",(master.groupby("Education")["churn"].mean()*100).round(2))
print("\nChurn by marital status:\n",(master.groupby("Marital Status")["churn"].mean()*100).round(2))
print("\nChurn by enrollment type:\n",(master.groupby("Enrollment Type")["churn"].mean()*100).round(2))

fig,axes=plt.subplots(2,3,figsize=(16,9))
fig.suptitle("Block B — Churners vs Active Members",fontsize=14,fontweight="bold")

ax=axes[0,0]
bars=ax.bar(churn_by_tier.index,churn_by_tier.values,
            color=[TIER_COLORS[t] for t in churn_by_tier.index],width=0.5)
ax.axhline(master["churn"].mean()*100,color="black",linestyle="--",linewidth=1,
           label=f"Overall {master['churn'].mean()*100:.1f}%")
for b,v in zip(bars,churn_by_tier.values):
    ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.2,f"{v:.1f}%",ha="center",fontsize=11,fontweight="bold")
ax.set_title("Churn Rate by Tier ⭐",fontweight="bold"); ax.set_ylabel("Churn Rate (%)"); ax.legend(fontsize=9)
ax.set_ylim(0,churn_by_tier.max()*1.4)

ax=axes[0,1]
for label,color in PALETTE.items():
    ax.hist(master[master["churn_label"]==label]["CLV"],bins=50,alpha=0.65,
            label=label,color=color,edgecolor="none")
ax.set_title("CLV: Churners vs Active",fontweight="bold"); ax.set_xlabel("CLV ($)"); ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

ax=axes[0,2]
for label,color in PALETTE.items():
    ax.hist(master[master["churn_label"]==label]["tenure_months"],bins=30,alpha=0.65,
            label=label,color=color,edgecolor="none",density=True)
ax.set_title("Tenure: Churners vs Active",fontweight="bold"); ax.set_xlabel("Tenure (months)"); ax.legend(fontsize=9)

ax=axes[1,0]
act_data=[master[master["churn_label"]==l]["activity_rate"].values for l in ["Active","Churned"]]
bp=ax.boxplot(act_data,labels=["Active","Churned"],patch_artist=True,
              medianprops=dict(color="white",linewidth=2))
for patch,color in zip(bp["boxes"],[PALETTE["Active"],PALETTE["Churned"]]):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_title("Activity Rate: Churners vs Active",fontweight="bold"); ax.set_ylabel("Active months / Total months")

ax=axes[1,1]
for label,color in PALETTE.items():
    ax.hist(np.log1p(master[master["churn_label"]==label]["total_points_earned"]),
            bins=40,alpha=0.65,label=label,color=color,edgecolor="none")
ax.set_title("Log(Points Earned): Churners vs Active",fontweight="bold"); ax.legend(fontsize=9)

ax=axes[1,2]
edu_churn=(master.groupby("Education")["churn"].mean()*100)
edu_vals=[edu_churn.get(e,0) for e in edu_order]
ax.barh(edu_order,edu_vals,color=["#D3D1C7","#B4B2A9","#378ADD","#185FA5","#0C447C"])
ax.axvline(master["churn"].mean()*100,color="red",linestyle="--",linewidth=1)
for i,v in enumerate(edu_vals): ax.text(v+0.1,i,f"{v:.1f}%",va="center",fontsize=9)
ax.set_title("Churn Rate by Education",fontweight="bold"); ax.set_xlabel("Churn Rate (%)")

plt.tight_layout(); plt.savefig("outputs/charts/BlockB_Churn.png",bbox_inches="tight"); plt.close()
print("[ok] BlockB saved")

# ============================================================
# BLOCK C — Flight Behaviour
# ============================================================
print("\n=== BLOCK C STATS ===")
print("Avg flights/month by tier:\n",master.groupby("Loyalty Card")["avg_flights_per_month"].mean().reindex(["Star","Nova","Aurora"]).round(3))
print("\nAvg CLV by tier:\n",master.groupby("Loyalty Card")["CLV"].mean().reindex(["Star","Nova","Aurora"]).round(0))
print("\nActivity rate by tier:\n",master.groupby("Loyalty Card")["activity_rate"].mean().reindex(["Star","Nova","Aurora"]).round(3))

fig,axes=plt.subplots(2,3,figsize=(16,9))
fig.suptitle("Block C — Flight Behaviour by Tier",fontsize=14,fontweight="bold")

ax=axes[0,0]
tf=master.groupby("Loyalty Card")["avg_flights_per_month"].mean().reindex(["Star","Nova","Aurora"])
bars=ax.bar(tf.index,tf.values,color=[TIER_COLORS[t] for t in tf.index],width=0.5)
for b,v in zip(bars,tf.values): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.005,f"{v:.3f}",ha="center",fontsize=10)
ax.set_title("Avg Flights/Month by Tier",fontweight="bold"); ax.set_ylabel("Avg flights per month")

ax=axes[0,1]
pts=master.groupby("Loyalty Card")[["total_points_earned","total_points_redeemed"]].mean().reindex(["Star","Nova","Aurora"])
x,w=np.arange(3),0.35
ax.bar(x-w/2,pts["total_points_earned"],width=w,label="Earned",color=["#9FE1CB","#5DCAA5","#1D9E75"])
ax.bar(x+w/2,pts["total_points_redeemed"],width=w,label="Redeemed",color=["#F5C4B3","#F0997B","#D85A30"])
ax.set_xticks(x); ax.set_xticklabels(["Star","Nova","Aurora"])
ax.set_title("Avg Points: Earned vs Redeemed",fontweight="bold"); ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1000:.0f}K"))

ax=axes[0,2]
bp=ax.boxplot([master[master["Loyalty Card"]==t]["CLV"].values for t in ["Star","Nova","Aurora"]],
              labels=["Star","Nova","Aurora"],patch_artist=True,medianprops=dict(color="white",linewidth=2))
for patch,color in zip(bp["boxes"],TIER_COLORS.values()): patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_title("CLV by Tier",fontweight="bold"); ax.set_ylabel("CLV ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

ax=axes[1,0]
monthly=flights.groupby(["Year","Month"])["Total Flights"].sum().reset_index()
monthly["period"]=monthly["Year"].astype(str)+"-"+monthly["Month"].astype(str).str.zfill(2)
ax.plot(range(len(monthly)),monthly["Total Flights"],color="#185FA5",marker="o",markersize=4,linewidth=2)
ax.fill_between(range(len(monthly)),monthly["Total Flights"],alpha=0.1,color="#185FA5")
ax.set_xticks(range(len(monthly))); ax.set_xticklabels(monthly["period"],rotation=45,fontsize=7)
ax.set_title("Total Flights per Month 2017–2018",fontweight="bold"); ax.set_ylabel("Total Flights")

ax=axes[1,1]
sample=master.sample(3000,random_state=42)
for tier,color in TIER_COLORS.items():
    sub=sample[sample["Loyalty Card"]==tier]
    ax.scatter(sub["total_distance_all"],sub["CLV"],alpha=0.3,color=color,label=tier,s=15)
ax.set_title("Distance vs CLV by Tier",fontweight="bold"); ax.set_xlabel("Total Distance (km)"); ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1000:.0f}K"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))

ax=axes[1,2]
bp2=ax.boxplot([master[master["Loyalty Card"]==t]["activity_rate"].values for t in ["Star","Nova","Aurora"]],
               labels=["Star","Nova","Aurora"],patch_artist=True,medianprops=dict(color="white",linewidth=2))
for patch,color in zip(bp2["boxes"],TIER_COLORS.values()): patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_title("Activity Rate by Tier",fontweight="bold"); ax.set_ylabel("Active months / Total months")

plt.tight_layout(); plt.savefig("outputs/charts/BlockC_FlightBehaviour.png",bbox_inches="tight"); plt.close()
print("[ok] BlockC saved")

# ============================================================
# BLOCK D — Seasonality
# ============================================================
print("\n=== BLOCK D STATS ===")
print("Flights by month:\n",flights.groupby("Month")["Total Flights"].sum().to_string())
cancel=master[master["churn"]==1].copy()
print("\nCancellations by month:\n",cancel["Cancellation Month"].value_counts().sort_index().to_string())
print("\nPeak flight months:\n",flights.groupby(["Year","Month"])["Total Flights"].sum().reset_index().nlargest(5,"Total Flights").to_string(index=False))

fig,axes=plt.subplots(2,2,figsize=(14,9))
fig.suptitle("Block D — Seasonality & Temporal Patterns",fontsize=14,fontweight="bold")

ax=axes[0,0]
hm=flights.groupby(["Year","Month"])["Total Flights"].sum().unstack()
sns.heatmap(hm,ax=ax,cmap="YlOrRd",annot=True,fmt=",",linewidths=0.5)
ax.set_title("Flights Heatmap — Year × Month",fontweight="bold")

ax=axes[0,1]
pm=flights.groupby(["Year","Month"])["Points Accumulated"].sum().reset_index()
pm["period"]=pm["Year"].astype(str)+"-"+pm["Month"].astype(str).str.zfill(2)
ax.bar(pm["period"],pm["Points Accumulated"],color="#378ADD",alpha=0.8,edgecolor="none")
ax.tick_params(axis="x",rotation=45,labelsize=7)
ax.set_title("Points Accumulated per Month",fontweight="bold"); ax.set_ylabel("Points")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1e6:.1f}M"))

ax=axes[1,0]
month_names=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
cm=cancel["Cancellation Month"].value_counts().sort_index()
vals=[cm.get(i,0) for i in range(1,13)]
bars=ax.bar(month_names,vals,color="#D85A30",alpha=0.8,edgecolor="none")
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,str(v),ha="center",fontsize=8)
ax.set_title("Cancellations by Month",fontweight="bold"); ax.set_ylabel("Cancellations")

ax=axes[1,1]
ey=master.groupby("Enrollment Year").size(); cy=master[master["churn"]==1].groupby("Cancellation Year").size()
ax.bar(ey.index.astype(int)-0.2,ey.values,width=0.4,label="Enrollments",color="#1D9E75",alpha=0.8)
ax.bar(cy.index.astype(int)+0.2,cy.values,width=0.4,label="Cancellations",color="#D85A30",alpha=0.8)
ax.set_title("Enrollments vs Cancellations by Year",fontweight="bold"); ax.legend(fontsize=9)

plt.tight_layout(); plt.savefig("outputs/charts/BlockD_Seasonality.png",bbox_inches="tight"); plt.close()
print("[ok] BlockD saved")

# ============================================================
# BLOCK E — Correlation Matrix
# ============================================================
numeric_cols=["churn","CLV","Salary","tenure_months","tier_encoded","edu_encoded",
              "total_flights_all","total_distance_all","total_points_earned",
              "total_points_redeemed","avg_flights_per_month","activity_rate",
              "redemption_ratio","is_promo_member","salary_known",
              "flights_last6m","flights_last3m","flight_trend","recency_drop"]
corr=master[numeric_cols].corr()

print("\n=== TOP CORRELATIONS WITH CHURN ===")
cc=corr["churn"].drop("churn").abs().sort_values(ascending=False)
print(cc.round(4).to_string())
print("\nSigned correlations:")
print(corr["churn"].drop("churn").sort_values().round(4).to_string())

fig,ax=plt.subplots(figsize=(14,11))
mask=np.triu(np.ones_like(corr,dtype=bool))
sns.heatmap(corr,mask=mask,ax=ax,annot=True,fmt=".2f",cmap="RdYlGn",
            center=0,vmin=-1,vmax=1,linewidths=0.4,square=True,annot_kws={"size":8})
ax.set_title("Correlation Matrix — Key Features vs Churn",fontweight="bold",fontsize=13)
plt.tight_layout(); plt.savefig("outputs/charts/BlockE_Correlation.png",bbox_inches="tight"); plt.close()
print("[ok] BlockE saved")

print("\n[ok] ALL EDA COMPLETE — charts in outputs/charts/")
