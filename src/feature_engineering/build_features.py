import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.logger import logger

def build_features(full_df: pd.DataFrame, test_size: float = 0.2) -> pd.DataFrame:
    logger.info("Building features...")
    X = full_df[
        ['most ads hour', 'total ads', 'Friday', 'Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']]
    treatment = full_df['treatment']
    y = full_df['converted']
    X_train, X_test, treatment_train, treatment_test, y_train, y_test = train_test_split(X, treatment, y, test_size=test_size,
                                                                                         random_state=42, stratify=treatment)

    return X_train, X_test, treatment_train, treatment_test, y_train, y_test
