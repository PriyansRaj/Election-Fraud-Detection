from src.error import CustomError
from src.logging import logger
import pandas as pd
import sys
import os
import pickle
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor 

from sklearn.cluster import DBSCAN, KMeans, OPTICS, MeanShift, AgglomerativeClustering, Birch
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope

def read_csv(csv_path: str) -> pd.DataFrame:
   
    logger.info(f"Reading CSV file from path: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"CSV loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        logger.info(f"Error while reading CSV: {e}")
        raise CustomError(e, sys)

def save_df(df: pd.DataFrame, save_path: str):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info(f"File saved successfully: {save_path}")
    except Exception as e:
        logger.error(f"Failed to save file at {save_path}: {e}")
        raise CustomError(e, sys)


def save_obj(obj, save_path:str):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path,'wb') as f:
            pickle.dump(obj,f)
        logger.info(f"File saved successfully: {save_path}")
    except Exception as e:
        logger.error(f"Failed to save file at {save_path}: {e}")
        raise CustomError(e, sys)

def get_models(random_state=42):
   
        models = {
            "IsolationForest": IsolationForest(
                n_estimators=200, contamination=0.05, random_state=random_state
            ),
            "LocalOutlierFactor": LocalOutlierFactor(
                n_neighbors=20, contamination=0.05
            ),
            "OneClassSVM": OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"),
            "EllipticEnvelope": EllipticEnvelope(contamination=0.05, random_state=random_state),
            "KMeans": KMeans(n_clusters=5, random_state=random_state),
            "DBSCAN": DBSCAN(eps=0.5, min_samples=5),
            "OPTICS": OPTICS(min_samples=5),
            "MeanShift": MeanShift(),
            "AgglomerativeClustering": AgglomerativeClustering(n_clusters=5),
            "Birch": Birch(n_clusters=5),
        }

        return models


def load_obj(obj_path:str):
    with open(obj_path,'rb') as f:
        obj = pickle.load(f)
    return obj