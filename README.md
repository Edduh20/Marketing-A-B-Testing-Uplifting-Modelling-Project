# Marketing A/B Testing and Uplift Modeling

🔗 **[View Live Dashboard](https://marketing-a-b-testing-uplifting-modelling-project.streamlit.app/)**

## Overview
This project analyzes a marketing campaign experiment to determine whether the ad campaign significantly increased conversions, then goes further using uplift modeling to identify *which specific users* the ad actually influenced enabling a targeted, cost-efficient recommendation instead of blanket ad spend.

## Problem Statement
A company ran an ad campaign against a control group (PSA). Two questions:
1. Did the ad campaign significantly increase conversions?
2. Beyond the average effect which users convert *because* of the ad, versus users who would convert regardless, never convert or actively convert less when shown the ad?

## Dataset
[Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) (Kaggle). 588,101 users, mapping test group (ad/psa), conversion outcome and ad exposure details.

## Methodology

**1. Exploratory Data Analysis** — group sizes, conversion rates, exposure distribution, timing patterns.

**2. Statistical Significance Testing** — two-proportion z-test comparing ad vs. psa conversion rates.
- Result: z = 7.37, p < 0.001 — statistically significant.

**3. Power Analysis** — validated the experiment's sample size was sufficient to detect the observed effect.
- Effect size (Cohen's h): 0.053 (small) | Power: >0.999

**4. Uplift Modeling** — trained a T-Learner-style uplift model (`sklift.TwoModels`, XGBoost base estimators) to estimate individual-level treatment effects.
- Qini AUC: 0.11.

**5. Segmentation** — classified users into four behavioral segments using the standard uplift framework:
- **Persuadables** (13.6%) — convert only when shown the ad
- **Sure Things** (36.4%) — convert regardless
- **Lost Causes** (36.4%) — never convert
- **Sleeping Dogs** (13.6%) — convert *less* when shown the ad

**6. Business Translation** — validated segments against real observed outcomes and quantified targeting impact.

## Key Results

| Segment | PSA Rate | Ad Rate | Lift Ratio |
|---|---|---|---|
| Persuadables | 1.01% | 1.67% | **1.67** |
| Sure Things | 4.09% | 5.89% | 1.44 |
| Lost Causes | 0.28% | 0.35% | 1.23 |
| Sleeping Dogs | 0.79% | 0.42% | **0.53** |

Overall campaign lift: 1.41

## Recommendation
Restrict ad targeting to the Persuadables segment (13.6% of users), where the ad shows the strongest incremental lift (1.67 vs. 1.41 overall). Avoid targeting Sleeping Dogs (13.6%), where the ad measurably reduces conversion likelihood. Sure Things and Lost Causes (72.8% combined) show minimal differential response and represent low-value targets either way.

## Tech Stack
`pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `scikit-uplift`, `xgboost`, `matplotlib`, `seaborn`, `streamlit`, `joblib`

## Project Structure
```text
├── data/                          # Dataset
├── app/                           # Streamlit dashboard
├── logs/ 
├── models/                        # Saved trained model
├── notebooks/                     # EDA and modeling notebooks
├── reports/
    └── charts/                    # Saved plots (Qini curve)
│   └── figures/                   # Saved insights
├── src/
│   ├── data_ingestion/
│   ├── data_validation/
│   ├── data_transformation/
│   ├── feature_engineering/
│   ├── model_training/
│   ├── model_evaluation/
│   └── pipeline/                  # Pipeline entry point
│   ├── prediction/
│   ├── statistical_test/
│   └── utils/                                           

```

## How to Run

```bash
# Run the full pipeline
python -m src.pipeline.pipeline

# Launch the dashboard
streamlit run app/app.py
```





## Author
Edwin Chacha