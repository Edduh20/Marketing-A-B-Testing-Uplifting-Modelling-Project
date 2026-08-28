import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

marketing_data = load_data("data/marketing_AB.csv")
business_segments = load_data("reports/figures/business_segments.csv")
segment_rates = load_data("reports/figures/segment_rates.csv")



st.set_page_config(page_title="Marketing AB Testing & Uplift Modelling", layout="wide")
st.title('MARKETING EXPERIMENT & UPLIFT ANALYTICS')
st.divider()

st.header('EXPERIMENT OVERVIEW')
col1, col2, col3, col4 = st.columns(4)
col1.metric('Total Users', marketing_data["user id"].value_counts().sum())
# col2.metric('Ad Group', marketing_data["test group"].groupby(marketing_data["ad"]).value_counts().sum())
overall_ad_rate = business_segments[business_segments["treatment"]==1]["converted"].mean()
overall_psa_rate = business_segments[business_segments["treatment"]==1]["converted"].mean()
col3.metric('Overall Lift', np.divide(overall_ad_rate,  overall_psa_rate))
col4.metric('Sig.', '')
st.divider()

st.header('A/B TEST RESULTS')
col1, col2, col3, col4 = st.columns(4)
col1.metric('PSA Rate', '')
col2.metric('AD Rate', '')
col3.metric('Lift', '')
col4.metric('Power', '')

converted_pct = marketing_data.groupby("test group")["converted"].mean() * 100
fig, ax = plt.subplots()
ax.bar(x=converted_pct.index, height=converted_pct.values)
plt.title("Conversion Rate: Ad vs PSA")
plt.xlabel('Test Group')
plt.ylabel('Conversion Rate')
st.pyplot()
st.divider()

st.header('UPLIFT MODEL PERFORMANCE')
col1, col2 = st.columns(2)
with col1:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(base_dir, 'reports/charts/qini_curve.png')
    st.image(image_path, width=300)
    st.metric('', '')
with col2:
    plt.hist(x=business_segments['uplift_score'], bins=30)
    plt.title('UPLIFT SCORE DISTRIBUTION')
    plt.xlabel('Uplift Score')
    plt.ylabel('Frequency')
    st.pyplot(fig=plt.gcf())
st.divider()

st.header('CUSTOMER SEGMENTS')
st.dataframe(segment_rates, hide_index=True)
fig, ax = plt.subplots()
ax.bar(x=segments_rates)
st.pyplot(bar)
st.divider()

st.header('SEGMENT EXPLORER')
st.selectbox("Select a Segment:", options=segment_rates['quadrant_segments'])

st.divider()

st.header('RECOMMENDATION')
st.info('Restrict ad targeting to the Persuadables segment (13.6% of users), where the ad shows the strongest incremental lift. '
           'Avoid targeting Sleeping Dogs (13.6%), where the ad measurably reduces conversion likelihood. '
           'Sure Things and Lost Causes (72.8% combined) show minimal differential response and represent low-value targets for either inclusion or exclusion.')
