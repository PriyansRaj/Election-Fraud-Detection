import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from src.utils import save_df,save_obj,get_models
from src.evaluation import select_best_model
from src.evaluation import evaluate_clustering, evaluate_anomaly  
from src.logging import logger
from src.error import CustomError
import sys

class ModelTrainer:
    def __init__(self):
        self.csv_path = os.path.join("data", "processed", "preprocessed.csv")
        if not os.path.exists(self.csv_path):
            raise CustomError(f"File not found: {self.csv_path}",sys)

        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded data from {self.csv_path}, shape={self.df.shape}")

        self.pca = PCA(n_components=10, random_state=42)

    def split_data(self):
       
        X_train, X_test = train_test_split(self.df, test_size=0.3, random_state=42)
        return X_train, X_test

    def reduce_dimension(self):
        X_train, X_test = self.split_data()
        X_train_pca = self.pca.fit_transform(X_train)
        X_test_pca = self.pca.transform(X_test)
        logger.info("PCA transformation applied successfully.")
        return X_train_pca, X_test_pca

    def evaluate(self):
        models = get_models()
        X_train_pca, _ = self.reduce_dimension()

        for name, model in models.items():
            print(f"\n🔹 Evaluating {name}...")
            if "Cluster" in name or name in ["KMeans", "DBSCAN", "OPTICS", "Birch", "MeanShift"]:
                evaluate_clustering(model, X_train_pca)
            else:
                evaluate_anomaly(model, X_train_pca)
        logger.info("All models evaluated successfully.")

    def get_best_model(self):
        X_train_pca, X_test_pca = self.reduce_dimension()
        best_model_train, results_df_train = select_best_model(X_train_pca)
        best_model_test, results_df_test = select_best_model(X_test_pca)

        os.makedirs("artifacts/results", exist_ok=True)
        save_df(results_df_train, "artifacts/results/result_train.csv")
        save_df(results_df_test, "artifacts/results/result_test.csv")

        print(f"\nBest model on TRAIN data: {best_model_train}")
        print(f"Best model on TEST data: {best_model_test}")
        os.makedirs("artifacts/models",exist_ok=True)
        save_obj(best_model_train,'artifacts/model.best_train_model.pkl')
        save_obj(best_model_train,'artifacts/model.best_test_model.pkl')
        logger.info("Best model selected and results saved.")
    

        return best_model_train, best_model_test

    def run(self):
       
        logger.info("Starting Model Trainer pipeline...")
        self.evaluate()
        best_train, best_test = self.get_best_model()
        logger.info(f"Pipeline complete. Best models → Train: {best_train}, Test: {best_test}")
        print("\nModel training and evaluation complete!")


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
