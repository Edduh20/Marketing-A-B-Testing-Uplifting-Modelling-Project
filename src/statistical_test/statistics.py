import pandas as pd
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportions_ztest
from src.utils.logger import logger

def statistical_test(df: pd.DataFrame):
    logger.info("Running statistical significance test...")
    conversions = pd.crosstab(df["test group"], df["converted"])[True]
    test_group = df["test group"].value_counts()

    z_stat, p_value = proportions_ztest(conversions, test_group)
    logger.info(f"Z-statistic: {z_stat:.4f}, P-value: {p_value:.6f}")

    if p_value < 0.05:
        logger.info("Result: statistically significant (reject null hypothesis)")
    else:
        logger.info("Result: not statistically significant (fail to reject null hypothesis)")

    p_ad = df[df["test group"] == "ad"]["converted"].mean()
    p_psa = df[df["test group"] == "psa"]["converted"].mean()

    effect_size = proportion_effectsize(p_ad, p_psa)
    logger.info(f"Effect size: {effect_size:.4f}")

    n_ad = test_group["ad"]
    n_psa = test_group["psa"]
    power_analysis = NormalIndPower()
    power = power_analysis.solve_power(effect_size=effect_size, nobs1=n_psa, ratio=n_ad / n_psa, alpha=0.05, power=None)
    logger.info(f"Power analysis: {power:.4f}")

    return z_stat, p_value, effect_size, power
