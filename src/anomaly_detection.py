import os
import numpy as np
import pandas as pd
from src.utils import load_obj, save_df
from src.error import CustomError
from src.logging import logger
import sys
from src.data_preprocessing import DataPreprocessing
def predict(df_path: str) -> pd.DataFrame:
    """
    Full inference pipeline:
    1. Load preprocessing pipeline
    2. Transform raw input
    3. Load best model
    4. Predict fraud risk
    """
    try:

        dp = DataPreprocessing(csv_path=df_path)
        df = dp.run()
        # -------------------------
        # 2️⃣ Load trained model
        # -------------------------
        model_path = os.path.join("artifacts", "models", "model.best_train_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model file missing. Train model first.")
        model = load_obj(model_path)
        logger.info(f"✅ Model loaded successfully from: {model_path}")

        # -------------------------
        # 3️⃣ Predict anomaly scores
        # -------------------------
        if hasattr(model, "decision_function"):
            scores = -model.decision_function(df)
        elif hasattr(model, "score_samples"):
            scores = -model.score_samples(df)
        else:
            logger.warning("⚠️ Model lacks scoring; using zeros.")
            scores = np.zeros(len(df))

        # Normalize scores
        min_s, max_s = np.min(scores), np.max(scores)
        norm_scores = (scores - min_s) / (max_s - min_s + 1e-8)

        # -------------------------
        # 4️⃣ Dynamic thresholding
        # -------------------------
        mean_s, std_s = np.mean(norm_scores), np.std(norm_scores)
        z_scores = (norm_scores - mean_s) / (std_s + 1e-8)
        fraud_flag = (z_scores > 2.5).astype(int)
        fraud_rate = fraud_flag.mean() * 100

        if fraud_rate > 10:
            threshold = np.percentile(norm_scores, 99)
            fraud_flag = (norm_scores >= threshold).astype(int)
            fraud_rate = fraud_flag.mean() * 100
            logger.warning(f"⚠️ Adjusted threshold to top 1% (fraud_rate={fraud_rate:.2f}%)")

        logger.info(f"✅ Fraud rate after calibration: {fraud_rate:.2f}%")

        # -------------------------
        # 5️⃣ Combine + save results
        # -------------------------
        result_df = df.copy()
        result_df["fraud_score"] = norm_scores
        result_df["fraud_flag"] = fraud_flag

        os.makedirs("artifacts/predictions", exist_ok=True)
        save_path = os.path.join("artifacts", "predictions", "fraud_predictions.csv")
        save_df(df=result_df, save_path=save_path)
        logger.info(f"✅ Predictions saved to {save_path}")

        return result_df

    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        raise CustomError(e, sys)
