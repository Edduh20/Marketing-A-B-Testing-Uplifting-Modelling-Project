import os
from io import BytesIO
import streamlit as st
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

@st.cache_data
def load_metrics(file_path):
    return json.load(open(file_path))

marketing_data = load_data("data/marketing_AB.csv")
business_segments = load_data("reports/figures/business_segments.csv")
segment_rates = load_data("reports/figures/segment_rates.csv")
metrics = load_metrics("reports/figures/metrics.json")



st.set_page_config(page_title="Marketing AB Testing & Uplift Modelling", layout="wide")
st.title('MARKETING EXPERIMENT & UPLIFT ANALYTICS')
st.divider()

st.header('EXPERIMENT OVERVIEW')
ad_count = metrics["ad_group_size"]
overall_lift = metrics["overall_lift"]
col1, col2, col3, col4 = st.columns(4)
col1.metric('Total Users', marketing_data["user id"].value_counts().sum())
col2.metric('Ad Group', ad_count)
col3.metric('Overall Lift', f"{overall_lift:.2f}×")
col4.metric('Sig.', f"p < 0.001 ✓")
st.divider()

st.header('A/B TEST RESULTS')
psa_rate = metrics["overall_psa_rate"]
ad_rate = metrics["overall_ad_rate"]
power = metrics["power"]
col1, col2, col3, col4 = st.columns(4)
col1.metric('PSA Rate', f"{psa_rate:.2%}")
col2.metric('AD Rate', f"{ad_rate:.2%}")
col3.metric('Lift', f"{overall_lift:.2f}×")
col4.metric('Power', f"{power:.0%}")

converted_pct = marketing_data.groupby("test group")["converted"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x=converted_pct.index, height=converted_pct.values)
ax.set_title("Conversion Rate: Ad vs PSA")
ax.set_xlabel('Test Group')
ax.set_ylabel('Conversion Rate')

buf = BytesIO()
fig.savefig(buf, format="png", bbox_inches="tight")
st.image(buf, width=700)
st.divider()

st.header('UPLIFT MODEL PERFORMANCE')
col1, col2 = st.columns(2)
with col1:
    qini_score = metrics["qini_score"]
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    image_path = os.path.join(project_root, 'reports', 'charts', 'qini_curve.png')
    st.image(image_path, use_container_width=True)
    st.metric('AUC', f"{qini_score:.2f}")
with col2:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(x=business_segments['uplift_score'], bins=30)
    ax.set_title('UPLIFT SCORE DISTRIBUTION')
    ax.set_xlabel('Uplift Score')
    ax.set_ylabel('Frequency')

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    st.image(buf, width=700)
st.divider()

st.header('CUSTOMER SEGMENTS EXPLORER')
selected = st.selectbox("Select a Segment:", options=segment_rates['quadrant_segments'])
s = segment_rates[segment_rates["quadrant_segments"] == selected].iloc[0]
d = business_segments[business_segments["quadrant_segments"] == selected]
col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
col1.metric("Size", f"{s['Segment sizes']:,}")
col2.metric("Percentage", f"{s['Segment percentages']}")
col3.metric("Ad Rate", f"{s['ad_rate']:.2%}")
col4.metric("PSA Rate", f"{s['psa_rate']:.2%}")
col5.metric("Lift", f"{s['lift_ratio']:.2f}×")
col6.metric("Avg Total Ads", f"{d['total ads'].mean():.1f}")
col7.metric("Avg Ads Hour", f"{d['most ads hour'].mean():.1f}")

day_cols = ['Friday', 'Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']
most_common_day = d[day_cols].sum().idxmax()

st.write(f"**Most Common Day:** {most_common_day}")
action_map = {
    "Persuadables": "🎯 TARGET",
    "Sure Things": "⏭️ SKIP",
    "Lost Causes": "⏭️ SKIP",
    "Sleeping Dogs": "⚠️ AVOID"
}

st.write(f"**Action:** {action_map[selected]}")

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(segment_rates))
width = 0.35

ax.bar(x - width/2, segment_rates["psa_rate"], width, label="PSA Rate")
ax.bar(x + width/2, segment_rates["ad_rate"], width, label="Ad Rate")

ax.set_xticks(x)
ax.set_xticklabels(segment_rates["quadrant_segments"])
ax.set_ylabel("Conversion Rate")
ax.set_title("Conversion Rate by Segment: Ad vs PSA")
ax.legend()

buf = BytesIO()
fig.savefig(buf, format="png", bbox_inches="tight")
st.image(buf, width=700)
st.divider()

st.header('RECOMMENDATION')
st.info('Restrict ad targeting to the Persuadables segment (13.6% of users), where the ad shows the strongest incremental lift. '
           'Avoid targeting Sleeping Dogs (13.6%), where the ad measurably reduces conversion likelihood. '
           'Sure Things and Lost Causes (72.8% combined) show minimal differential response and represent low-value targets for either inclusion or exclusion.')
st.divider()