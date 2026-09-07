import numpy as np
import pandas as pd
from src.utils.logger import logger


def segment_users(uplift_model, X_test, y_test, treatment_test):
    logger.info("Generating treatment/control predictions...")

    p_treated = uplift_model.estimator_trmnt.predict_proba(X_test)[:, 1]
    p_control = uplift_model.estimator_ctrl.predict_proba(X_test)[:, 1]

    treated_median = pd.Series(p_treated).median()
    control_median = pd.Series(p_control).median()
    logger.info(f"Treated median: {treated_median:.4f}, Control median: {control_median:.4f}")

    conditions = [
        (p_treated >= treated_median) & (p_control >= control_median),
        (p_treated < treated_median) & (p_control < control_median),
        (p_treated >= treated_median) & (p_control < control_median),
        (p_treated < treated_median) & (p_control >= control_median)
    ]
    labels = ["Sure Things", "Lost Causes", "Persuadables", "Sleeping Dogs"]
    quadrant_segments = np.select(conditions, labels, default="Unclassified")

    logger.info("Attaching segments to test data...")
    business_df = X_test.copy()
    business_df["uplift_score"] = uplift_model.predict(X_test)
    business_df["quadrant_segments"] = quadrant_segments
    business_df["converted"] = y_test
    business_df["treatment"] = treatment_test

    counts = business_df["quadrant_segments"].value_counts()
    percentages = (counts / len(business_df) * 100).apply(lambda x: f"{x:.2f}%")
    logger.info(f"Segment sizes:\n{counts}")
    logger.info(f"Segment percentages:\n{percentages}")

    logger.info("Calculating business metrics...")
    segment_rates = business_df.groupby(["quadrant_segments", "treatment"])["converted"].mean().unstack()
    segment_rates.columns = ["psa_rate", "ad_rate"]
    segment_rates["Segment sizes"] = counts
    segment_rates["Segment percentages"] = percentages
    segment_rates["lift_ratio"] = segment_rates["ad_rate"] / segment_rates["psa_rate"]
    logger.info(f"Segment rates and lift ratios:\n{segment_rates}")

    overall_ad_rate = business_df[business_df["treatment"] == 1]["converted"].mean()
    overall_psa_rate = business_df[business_df["treatment"] == 0]["converted"].mean()
    overall_lift = overall_ad_rate / overall_psa_rate
    logger.info(f"Overall lift: {overall_lift:.4f} (ad={overall_ad_rate:.4f}, psa={overall_psa_rate:.4f})")

    total_users = len(business_df)
    persuadable_count = (business_df["quadrant_segments"] == "Persuadables").sum()
    pct_budget = np.divide(persuadable_count, total_users) * 100
    logger.info(f"Persuadables represent {pct_budget:.2f}% of users")

    return business_df, segment_rates, overall_lift, pct_budget, overall_ad_rate, overall_psa_rate