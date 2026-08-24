import pandas as pd
from src.utils.logger import logger

def transform(df: pd.DataFrame):
    logger.info("Starting transformation...")
    df["treatment"] = df["test group"].map({"ad":1, "psa":0})
    df_encoded = pd.get_dummies(df["most ads day"])
    full_df = pd.concat([df, df_encoded], axis=1)
    return full_df

