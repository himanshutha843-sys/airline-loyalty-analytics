# ============================================================
# dashboard/app.py — Streamlit Dashboard
# Airline Loyalty Analytics Platform
# 4 Pages: Executive | Churn Center | Segments | Retention
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Airline Loyalty Analytics",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border-left: 4px solid #185FA5;
    padding: 16px 20px;
    border-radius: 8px;
    margin-bottom: 12px;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #185FA5; }
.metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
.risk-high    { color: #D85A30; font-weight: 600; }
.risk-medium  { color: #F0993B; font-weight: 600; }
.risk-low     { color: #1D9E75; font-weight: 600; }
.segment-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 0.78rem;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

SEGMENT_COLORS = {
    "VIP Loyalist":       "#BA7517",
    "Silent High Value":  "#185FA5",
    "Growth Potential":   "#1D9E75",
    "Reward Hunter":      "#9B59B6",
    "Dormant At-Risk":    "#D85A30",
}
TIER_COLORS = {"Star":"#888780","Nova":"#378ADD","Aurora":"#BA7517"}

# ── Load data ────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("../data/processed/master_final.csv")
    df["churn_label"] = df["churn"].map({0:"Active",1:"Churned"})
    return df

df = load_data()

# ── Sidebar navigation ───────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/airplane-mode-on.png", width=60)
st.sidebar.title("✈️ Loyalty Analytics")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Executive Overview",
     "🚨 Churn Center",
     "👥 Customer Segments",
     "🎯 Retention Action Center"],
    index=0
)
st.sidebar.markdown("---")
st.sidebar.caption("Data: 2017–2018 | 16,737 Members")
st.sidebar.caption("Model: XGBoost | AUC: 0.9734")

# ============================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ============================================================
if page == "📊 Executive Overview":
    st.title("📊 Executive Overview")
    st.markdown("Real-time loyalty program health snapshot for leadership.")
    st.markdown("---")

    # KPI Row
    total        = len(df)
    churned      = df["churn"].sum()
    churn_rate   = df["churn"].mean() * 100
    high_risk    = (df["churn_risk_tier"]=="High Risk").sum()
    rev_at_risk  = df[df["churn_risk_tier"]=="High Risk"]["CLV"].sum()
    total_clv    = df["CLV"].sum()
    avg_clv      = df["CLV"].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Members",       f"{total:,}")
    c2.metric("Churned Members",     f"{churned:,}",    f"{churn_rate:.1f}% rate")
    c3.metric("High Risk Members",   f"{high_risk:,}",  "⚠️ Needs action")
    c4.metric("Revenue at Risk",     f"${rev_at_risk/1e6:.1f}M", "High-risk CLV")
    c5.metric("Total Program CLV",   f"${total_clv/1e6:.1f}M",  f"Avg ${avg_clv:,.0f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Segment distribution donut
        seg_counts = df["segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment","Count"]
        fig = px.pie(seg_counts, names="Segment", values="Count",
                     hole=0.45, title="Customer Segment Distribution",
                     color="Segment",
                     color_discrete_map=SEGMENT_COLORS)
        fig.update_traces(textposition="outside", textinfo="percent+label")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Churn risk distribution
        risk_counts = df["churn_risk_tier"].value_counts().reset_index()
        risk_counts.columns = ["Risk","Count"]
        risk_order = ["Low Risk","Medium Risk","High Risk"]
        risk_counts["Risk"] = pd.Categorical(risk_counts["Risk"], categories=risk_order, ordered=True)
        risk_counts = risk_counts.sort_values("Risk")
        fig2 = px.bar(risk_counts, x="Risk", y="Count",
                      title="Churn Risk Distribution",
                      color="Risk",
                      color_discrete_map={"Low Risk":"#1D9E75","Medium Risk":"#F0993B","High Risk":"#D85A30"},
                      text="Count")
        fig2.update_traces(textposition="outside")
        fig2.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        # CLV by segment bar
        clv_seg = df.groupby("segment")["CLV"].agg(["mean","sum"]).reset_index()
        clv_seg.columns = ["Segment","Avg CLV","Total CLV"]
        clv_seg = clv_seg.sort_values("Total CLV", ascending=True)
        fig3 = px.bar(clv_seg, x="Total CLV", y="Segment", orientation="h",
                      title="Total CLV by Segment",
                      color="Segment", color_discrete_map=SEGMENT_COLORS,
                      text=clv_seg["Total CLV"].apply(lambda x: f"${x/1e6:.1f}M"))
        fig3.update_traces(textposition="outside")
        fig3.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        # Cancellations by year trend
        cancel_yr = (df[df["churn"]==1]
                     .groupby("Cancellation Year").size().reset_index())
        cancel_yr.columns = ["Year","Cancellations"]
        fig4 = px.bar(cancel_yr, x="Year", y="Cancellations",
                      title="Cancellations by Year (Accelerating Trend)",
                      color="Cancellations",
                      color_continuous_scale=["#9FE1CB","#D85A30"])
        fig4.update_layout(coloraxis_showscale=False, height=350)
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔑 Key Findings")
    col_a, col_b, col_c = st.columns(3)
    col_a.info("**50% of churners leave within 8 months** of joining. Early intervention (months 3–8) is highest-leverage.")
    col_b.warning(f"**${rev_at_risk/1e6:.1f}M CLV at risk** from {high_risk:,} high-risk members. Immediate retention action needed.")
    col_c.success("**VIP Loyalists (51.8%)** drive 41.5% of total CLV at only 2% churn rate — protect this segment above all.")


# ============================================================
# PAGE 2: CHURN CENTER
# ============================================================
elif page == "🚨 Churn Center":
    st.title("🚨 Churn Prediction Center")
    st.markdown("Drill into churn risk by tier, segment, and individual customer.")
    st.markdown("---")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        tier_filter = st.multiselect("Filter by Tier",
            options=df["Loyalty Card"].unique(),
            default=list(df["Loyalty Card"].unique()))
    with col2:
        seg_filter = st.multiselect("Filter by Segment",
            options=df["segment"].unique(),
            default=list(df["segment"].unique()))
    with col3:
        risk_filter = st.multiselect("Filter by Risk Level",
            options=["Low Risk","Medium Risk","High Risk"],
            default=["Medium Risk","High Risk"])

    filtered = df[
        df["Loyalty Card"].isin(tier_filter) &
        df["segment"].isin(seg_filter) &
        df["churn_risk_tier"].isin(risk_filter)
    ]

    st.markdown(f"**{len(filtered):,} customers** match your filters")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Churn probability histogram
        fig = px.histogram(filtered, x="churn_probability", nbins=40,
                           title="Churn Probability Distribution (Filtered)",
                           color_discrete_sequence=["#185FA5"])
        fig.add_vline(x=0.3, line_dash="dash", line_color="#F0993B",
                      annotation_text="Medium risk threshold")
        fig.add_vline(x=0.6, line_dash="dash", line_color="#D85A30",
                      annotation_text="High risk threshold")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Churn rate by tier
        tier_churn = (filtered.groupby("Loyalty Card")
                              .agg(churn_rate=("churn","mean"),
                                   count=("Loyalty Number","count"))
                              .reset_index())
        tier_churn["churn_pct"] = tier_churn["churn_rate"]*100
        fig2 = px.bar(tier_churn, x="Loyalty Card", y="churn_pct",
                      title="Churn Rate by Tier (Filtered)",
                      color="Loyalty Card",
                      color_discrete_map=TIER_COLORS,
                      text=tier_churn["churn_pct"].apply(lambda x: f"{x:.1f}%"))
        fig2.update_traces(textposition="outside")
        fig2.update_layout(showlegend=False, height=350,
                           yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig2, use_container_width=True)

    # Feature importance context
    st.markdown("### 🔍 Top Churn Drivers (XGBoost Feature Importance)")
    drivers = pd.DataFrame({
        "Feature":    ["Flights Last 3 Months","Flights Last 6 Months",
                       "Promo Member","Tenure (months)","Max Single Month Flights",
                       "Active Months","Activity Rate","Flights 2018","Flights 2017","Flight Trend %"],
        "Importance": [0.4954,0.1277,0.0586,0.0376,0.0318,0.0277,0.0201,0.0180,0.0140,0.0139],
        "Direction":  ["Lower → Higher Churn","Lower → Higher Churn",
                       "Promo = Slightly Lower","Shorter → Higher Churn",
                       "Lower → Higher Churn","Lower → Higher Churn",
                       "Lower → Higher Churn","Lower → Higher Churn",
                       "Lower → Higher Churn","Negative Trend → Higher Churn"]
    })
    fig3 = px.bar(drivers, x="Importance", y="Feature", orientation="h",
                  title="Top 10 Churn Drivers",
                  color="Importance", color_continuous_scale="RdYlGn_r",
                  text=drivers["Importance"].apply(lambda x: f"{x:.3f}"))
    fig3.update_traces(textposition="outside")
    fig3.update_layout(coloraxis_showscale=False, height=400,
                       yaxis={"categoryorder":"total ascending"})
    st.plotly_chart(fig3, use_container_width=True)

    # Customer-level table
    st.markdown("### 📋 High-Risk Customer List")
    table_cols = ["Loyalty Number","Loyalty Card","segment","CLV",
                  "churn_probability","churn_risk_tier","recommended_action"]
    display_df = (filtered[table_cols]
                  .sort_values("churn_probability", ascending=False)
                  .head(50)
                  .rename(columns={
                      "Loyalty Number":"Member ID",
                      "Loyalty Card":"Tier",
                      "segment":"Segment",
                      "CLV":"CLV ($)",
                      "churn_probability":"Churn Prob",
                      "churn_risk_tier":"Risk Level",
                      "recommended_action":"Action"
                  }))
    display_df["CLV ($)"] = display_df["CLV ($)"].apply(lambda x: f"${x:,.0f}")
    display_df["Churn Prob"] = display_df["Churn Prob"].apply(lambda x: f"{x:.1%}")
    st.dataframe(display_df, use_container_width=True, height=350)


# ============================================================
# PAGE 3: CUSTOMER SEGMENTS
# ============================================================
elif page == "👥 Customer Segments":
    st.title("👥 Customer Segmentation")
    st.markdown("Interactive exploration of the 5 customer segments.")
    st.markdown("---")

    # Segment selector
    selected_seg = st.selectbox("Select a segment to explore:",
        options=list(SEGMENT_COLORS.keys()) + ["All Segments"],
        index=len(SEGMENT_COLORS))

    seg_df = df if selected_seg=="All Segments" else df[df["segment"]==selected_seg]

    # Segment KPIs
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Members",       f"{len(seg_df):,}")
    c2.metric("Avg CLV",       f"${seg_df['CLV'].mean():,.0f}")
    c3.metric("Churn Rate",    f"{seg_df['churn'].mean()*100:.1f}%")
    c4.metric("Avg Activity",  f"{seg_df['activity_rate'].mean():.1%}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # CLV vs activity scatter
        sample = seg_df.sample(min(3000,len(seg_df)),random_state=42)
        fig = px.scatter(sample, x="activity_rate", y="CLV",
                         color="segment", symbol="Loyalty Card",
                         color_discrete_map=SEGMENT_COLORS,
                         title="Activity Rate vs CLV",
                         opacity=0.5, size_max=6,
                         hover_data=["Loyalty Number","tenure_months",
                                     "churn_probability"])
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Tier composition per segment
        tier_seg = (df.groupby(["segment","Loyalty Card"])
                      .size().reset_index(name="Count"))
        fig2 = px.bar(tier_seg, x="segment", y="Count",
                      color="Loyalty Card",
                      barmode="stack",
                      color_discrete_map=TIER_COLORS,
                      title="Tier Composition by Segment")
        fig2.update_layout(height=380, xaxis_tickangle=-20)
        st.plotly_chart(fig2, use_container_width=True)

    # Segment profile cards
    st.markdown("### 📋 Segment Profiles & Business Actions")

    segment_info = {
        "VIP Loyalist": {
            "emoji": "🏆", "risk": "Low",
            "desc": "Long-tenure, high-activity members. Core of the program. 41.5% of total CLV.",
            "action": "Surprise & delight: personalized anniversary rewards, early boarding, companion fares.",
            "urgency": "Maintenance"
        },
        "Silent High Value": {
            "emoji": "💎", "risk": "High",
            "desc": "High CLV but extremely low activity (6% activity rate). 49% churn rate — the most dangerous segment.",
            "action": "Re-engagement campaign: personal outreach, special bonus miles, targeted offers based on past routes.",
            "urgency": "🔴 URGENT"
        },
        "Growth Potential": {
            "emoji": "🌱", "risk": "Low-Medium",
            "desc": "Highest avg CLV ($27K) with moderate activity. These are your future VIPs.",
            "action": "Nurture journey: tier upgrade path communication, bonus miles for frequency milestones.",
            "urgency": "Invest"
        },
        "Reward Hunter": {
            "emoji": "🎯", "risk": "Medium",
            "desc": "Active flyers but lower CLV. Motivated primarily by points and rewards.",
            "action": "Points multiplier promotions, gamified challenges, redemption reminders.",
            "urgency": "Engage"
        },
        "Dormant At-Risk": {
            "emoji": "⚠️", "risk": "High",
            "desc": "Recent drop in activity. Short tenure (avg 9 months). Likely disillusioned early members.",
            "action": "Win-back: 5,000 bonus miles + survey to understand reason for inactivity.",
            "urgency": "🔴 URGENT"
        },
    }

    cols = st.columns(3)
    for i, (seg, info) in enumerate(segment_info.items()):
        with cols[i % 3]:
            count = len(df[df["segment"]==seg])
            clv_share = df[df["segment"]==seg]["CLV"].sum() / df["CLV"].sum() * 100
            st.markdown(f"""
            <div style='background:#f8f9fa;border-left:4px solid {SEGMENT_COLORS[seg]};
                        padding:14px;border-radius:8px;margin-bottom:12px;'>
            <div style='font-size:1.3rem;font-weight:700;'>{info['emoji']} {seg}</div>
            <div style='font-size:0.8rem;color:#666;margin:4px 0;'>
                {count:,} members · {clv_share:.1f}% of CLV · Risk: {info['risk']}</div>
            <div style='font-size:0.82rem;margin:8px 0;'>{info['desc']}</div>
            <div style='font-size:0.8rem;background:#fff;padding:8px;border-radius:4px;
                        margin-top:6px;'><b>Action:</b> {info['action']}</div>
            <div style='font-size:0.78rem;margin-top:6px;color:{SEGMENT_COLORS[seg]};
                        font-weight:600;'>Priority: {info['urgency']}</div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# PAGE 4: RETENTION ACTION CENTER
# ============================================================
elif page == "🎯 Retention Action Center":
    st.title("🎯 Retention Action Center")
    st.markdown("Prioritized retention actions for every customer.")
    st.markdown("---")

    # Summary KPIs
    critical = (df["retention_priority"] >= 75).sum()
    high_p   = ((df["retention_priority"] >= 50) & (df["retention_priority"] < 75)).sum()
    est_save  = df[df["retention_priority"]>=75]["CLV"].sum() * 0.3  # 30% save assumption

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Critical Priority",  f"{critical:,}", "Immediate action needed")
    c2.metric("High Priority",       f"{high_p:,}",  "Action within 2 weeks")
    c3.metric("Est. Saveable CLV",   f"${est_save/1e6:.1f}M", "At 30% save rate")
    c4.metric("Total Actions Queued",f"{(df['retention_priority']>=25).sum():,}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Priority distribution
        priority_bins = pd.cut(df["retention_priority"],
                               bins=[0,25,50,75,100],
                               labels=["Low (0–25)","Medium (25–50)","High (50–75)","Critical (75–100)"])
        pb = priority_bins.value_counts().reset_index()
        pb.columns = ["Priority","Count"]
        fig = px.bar(pb, x="Priority", y="Count",
                     title="Retention Priority Distribution",
                     color="Priority",
                     color_discrete_map={
                         "Low (0–25)":"#1D9E75",
                         "Medium (25–50)":"#F0993B",
                         "High (50–75)":"#D85A30",
                         "Critical (75–100)":"#8B0000"},
                     text="Count")
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Action type distribution
        action_counts = df["recommended_action"].value_counts().reset_index()
        action_counts.columns = ["Action","Count"]
        action_counts["Short"] = action_counts["Action"].str[:45] + "..."
        fig2 = px.bar(action_counts, x="Count", y="Short", orientation="h",
                      title="Recommended Action Distribution",
                      color_discrete_sequence=["#185FA5"])
        fig2.update_layout(height=350, yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)

    # Filter + action table
    st.markdown("### 🎯 Action Queue")
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        min_priority = st.slider("Min Priority Score", 0, 100, 50)
    with col_f2:
        tier_f = st.multiselect("Tier", df["Loyalty Card"].unique(),
                                default=list(df["Loyalty Card"].unique()))
    with col_f3:
        seg_f = st.multiselect("Segment", df["segment"].unique(),
                               default=list(df["segment"].unique()))

    action_df = df[
        (df["retention_priority"] >= min_priority) &
        (df["Loyalty Card"].isin(tier_f)) &
        (df["segment"].isin(seg_f))
    ].sort_values("retention_priority", ascending=False)

    st.markdown(f"**{len(action_df):,} customers** in action queue")

    display_cols = ["Loyalty Number","Loyalty Card","segment","CLV",
                    "churn_probability","retention_priority",
                    "recommended_action","action_channel","action_timing"]
    disp = action_df[display_cols].head(100).copy()
    disp["CLV"]              = disp["CLV"].apply(lambda x: f"${x:,.0f}")
    disp["churn_probability"] = disp["churn_probability"].apply(lambda x: f"{x:.1%}")
    disp["retention_priority"]= disp["retention_priority"].apply(lambda x: f"{x:.0f}/100")
    disp.columns = ["Member ID","Tier","Segment","CLV","Churn Risk",
                    "Priority","Action","Channel","Timing"]
    st.dataframe(disp, use_container_width=True, height=450)

    # Download button
    csv = action_df[display_cols].to_csv(index=False)
    st.download_button(
        label="⬇️ Download Full Action Queue (CSV)",
        data=csv,
        file_name="retention_action_queue.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("### 💡 Executive Recommendations")

    col_cfo, col_cmo = st.columns(2)
    with col_cfo:
        st.markdown("#### CFO Recommendations")
        st.error("**1. Emergency retention budget: $2.1M**\nProtect $16.6M CLV at risk from 2,028 high-risk customers. 30% save rate = $5M return on $2.1M spend (2.4× ROI).")
        st.warning("**2. CLV-based tier assignment**\nCurrent tier system doesn't reflect true customer value — a Star member can have 3× the CLV of an Aurora. Restructure incentives around CLV quartiles, not just flight frequency.")
        st.info("**3. Early-tenure investment**\n50% of churners leave within 8 months. Shifting 15% of annual marketing budget to months 1–8 interventions can reduce churn by an estimated 18–25%.")

    with col_cmo:
        st.markdown("#### CMO Recommendations")
        st.error("**1. Reactivate 3,168 Silent High Value members**\nThis segment has $24.2M CLV and 49% churn rate. A targeted personal outreach campaign (not mass email) with route-specific offers could recover $7–10M.")
        st.warning("**2. Build a 'Month 6 Moment' campaign**\nAt month 6 tenure, send every new member a personalised milestone reward. Data shows this is the critical window before the churn cliff.")
        st.info("**3. Seasonal promotion timing**\nFlight volume peaks in June–August and December. Launch double-points campaigns in April–May and October to pull forward bookings and improve Q2/Q4 activity metrics.")
