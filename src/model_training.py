import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from src.error import CustomError
from src.logging import logger
from src.utils import save_df, save_obj


class ModelTrainer:
    """Train and persist the best anomaly detection model.

    Selection is based on a robust unsupervised validation metric measured on a
    holdout split. This avoids selecting a model only by score spread and keeps
    inference feature-space aligned with training data.
    """

    def __init__(self):
        self.csv_path = os.path.join("data", "processed", "preprocessed.csv")
        if not os.path.exists(self.csv_path):
            raise CustomError(f"File not found: {self.csv_path}", sys)

        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded data from {self.csv_path}, shape={self.df.shape}")

    @staticmethod
    def _build_candidates(random_state: int = 42) -> Dict[str, object]:
        return {
            "IsolationForest_2pct": IsolationForest(
                n_estimators=400,
                contamination=0.02,
                random_state=random_state,
                n_jobs=-1,
            ),
            "IsolationForest_5pct": IsolationForest(
                n_estimators=400,
                contamination=0.05,
                random_state=random_state,
                n_jobs=-1,
            ),
            "IsolationForest_8pct": IsolationForest(
                n_estimators=500,
                contamination=0.08,
                random_state=random_state,
                n_jobs=-1,
            ),
            "LOF_20_5pct": LocalOutlierFactor(
                n_neighbors=20,
                contamination=0.05,
                novelty=True,
            ),
            "LOF_35_5pct": LocalOutlierFactor(
                n_neighbors=35,
                contamination=0.05,
                novelty=True,
            ),
            "OneClassSVM_rbf_5pct": OneClassSVM(
                kernel="rbf",
                nu=0.05,
                gamma="scale",
            ),
        }

    @staticmethod
    def _get_anomaly_scores(model: object, x: pd.DataFrame) -> np.ndarray:
        if hasattr(model, "decision_function"):
            return -model.decision_function(x)
        if hasattr(model, "score_samples"):
            return -model.score_samples(x)
        return np.zeros(len(x))

    @staticmethod
    def _validation_metric(scores: np.ndarray) -> float:
        """Higher is better.

        Metric rewards strong tail separation while penalizing unstable
        distributions.
        """
        if scores.size == 0:
            return float("-inf")

        q50 = np.percentile(scores, 50)
        q90 = np.percentile(scores, 90)
        q99 = np.percentile(scores, 99)
        std = np.std(scores) + 1e-8

        tail_separation = (q99 - q90) / std
        global_spread = (q90 - q50) / std

        return float(0.7 * tail_separation + 0.3 * global_spread)

    def _split_data(self, test_size: float = 0.3, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train = self.df.sample(frac=1 - test_size, random_state=random_state)
        test = self.df.drop(train.index)
        return train.reset_index(drop=True), test.reset_index(drop=True)

    def select_best_model(self) -> Tuple[str, object, pd.DataFrame]:
        x_train, x_test = self._split_data()
        candidates = self._build_candidates()

        results = []
        best_name = ""
        best_model = None
        best_metric = float("-inf")

        for name, model in candidates.items():
            try:
                model.fit(x_train)
                test_scores = self._get_anomaly_scores(model, x_test)
                metric = self._validation_metric(test_scores)

                results.append({"model": name, "metric": metric})
                logger.info(f"{name} validation metric: {metric:.4f}")

                if metric > best_metric:
                    best_metric = metric
                    best_name = name
                    best_model = model
            except Exception as e:
                logger.warning(f"Model '{name}' failed during training/evaluation: {e}")

        if best_model is None:
            raise CustomError("No model trained successfully.", sys)

        results_df = pd.DataFrame(results).sort_values("metric", ascending=False)
        return best_name, best_model, results_df

    def run(self):
        logger.info("Starting Model Trainer pipeline...")

        best_name, best_model, results_df = self.select_best_model()

        os.makedirs("artifacts/results", exist_ok=True)
        save_df(df=results_df, save_path="artifacts/results/model_selection.csv")

        os.makedirs("artifacts/models", exist_ok=True)
        model_path = "artifacts/models/model.best_train_model.pkl"
        save_obj(obj=best_model, save_path=model_path)

        logger.info(f"Best model selected: {best_name}")
        logger.info(f"Best model saved to {model_path}")

        return best_name


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
