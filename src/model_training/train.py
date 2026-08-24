from xgboost import XGBClassifier
from sklift.models import TwoModels
from src.utils.logger import logger
from src.utils.helpers import save_object

def train(X_train, y_train, treatment_train):
    logger.info("Training model...")
    uplift_model = TwoModels(
        estimator_trmnt=XGBClassifier(),
        estimator_ctrl=XGBClassifier()
    )
    uplift_model.fit(
        X_train,
        y_train,
        treatment_train
    )
    save_object("models/Uplift-XGBClassifier-Model.joblib", uplift_model)
    return uplift_model
