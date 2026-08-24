from src.data_ingestion.collect_data import ingest_csv
from src.data_validation.validate_data import validate
from src.data_transformation.preprocess import transform
from src.feature_engineering.build_features import build_features
from src.statistical_test.statistics import statistical_test
from src.model_training.train import train
from src.model_evaluation.evaluate import evaluate
from src.prediction.predict import segment_users
from src.utils.logger import logger


def run_uplift_pipeline():
    logger.info("Starting training pipeline...")
    df = ingest_csv("data/marketing_AB.csv")

    required_columns = ["test group", "converted", "total ads", "most ads day", "most ads hour"]
    if not validate(df, required_columns):
        logger.error("Validation failed. Stopping pipeline.")
        return

    z_stat, p_value, effect_size, power = statistical_test(df)
    full_df = transform(df)
    X_train, X_test, treatment_train, treatment_test, y_train, y_test = build_features(full_df)
    uplift_model = train(X_train, y_train, treatment_train)
    y_preds, qini_score, uplift_k_score = evaluate(uplift_model, X_test, y_test, treatment_test)
    business_df, segment_rates, overall_lift, pct_budget = segment_users(uplift_model, X_test, y_test, treatment_test)
    business_df.to_csv("reports/figures/business_segments.csv", index=False)
    segment_rates.to_csv("reports/figures/segment_rates.csv")
    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    run_uplift_pipeline()




