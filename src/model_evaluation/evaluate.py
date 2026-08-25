import os
from sklift.metrics import qini_auc_score, uplift_at_k
from sklift.viz import plot_qini_curve
from src.utils.logger import logger


def evaluate(uplift_model, X_test, y_test, treatment_test, output_path: str = "reports/charts/qini_curve.png"):
    logger.info("Evaluating uplift model...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    y_preds = uplift_model.predict(X_test)

    qini_score = qini_auc_score(y_test, y_preds, treatment_test)
    logger.info(f"Qini AUC Score: {qini_score:.4f}")

    uplift_k_score = uplift_at_k(y_test, y_preds, treatment_test, strategy="overall", k=0.3)
    logger.info(f"Uplift K Score:{uplift_k_score:.4f}" )

    qini_curve = plot_qini_curve(y_test, y_preds, treatment_test, perfect=True)
    qini_curve.figure_.set_size_inches(12, 7)
    qini_curve.figure_.suptitle("Qini curve")
    qini_curve.figure_.tight_layout()
    qini_curve.figure_.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"Qini curve saved to {output_path}")
    return y_preds, qini_score, uplift_k_score

