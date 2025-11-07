from sklearn.metrics import silhouette_score
from sklearn.metrics import silhouette_score
from src.utils import get_models
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def evaluate_clustering(model, X):
    try:
        labels = model.fit_predict(X)
        if len(set(labels)) > 1:
            score = silhouette_score(X, labels)
            print(f"{model.__class__.__name__} → Silhouette Score: {score:.4f}")
        else:
            print(f"{model.__class__.__name__} → Only one cluster found.")
    except Exception as e:
        print(f"Could not evaluate {model.__class__.__name__}: {e}")


def evaluate_anomaly(model, X):
    try:
        model.fit(X)
        if hasattr(model, "decision_function"):
            scores = -model.decision_function(X)
        elif hasattr(model, "score_samples"):
            scores = -model.score_samples(X)
        else:
            scores = np.zeros(X.shape[0])

        plt.figure(figsize=(6,4))
        plt.hist(scores, bins=50, color='steelblue')
        plt.title(f"Anomaly Score Distribution - {model.__class__.__name__}")
        plt.xlabel("Anomaly Score")
        plt.ylabel("Frequency")
        plt.show()

        print(f"{model.__class__.__name__}: Mean={scores.mean():.3f}, Std={scores.std():.3f}")
    except Exception as e:
        print(f"Could not evaluate {model.__class__.__name__}: {e}")

def select_best_model(X):
    models = get_models()
    results = []

    for name, model in models.items():
        print(f"Evaluating {name}...")

        try:
            if name in ["KMeans", "DBSCAN", "OPTICS", "MeanShift", "AgglomerativeClustering", "Birch"]:
                labels = model.fit_predict(X)
                n_clusters = len(set(labels))
                if n_clusters > 1:
                    score = silhouette_score(X, labels)
                    print(f"{name} → Silhouette Score: {score:.4f}")
                    results.append({"Model": name, "Metric": "Silhouette", "Score": score})
                else:
                    print(f"{name} → Only one cluster found (skipping).")

        
            else:
                model.fit(X)
                if hasattr(model, "decision_function"):
                    scores = -model.decision_function(X)
                elif hasattr(model, "score_samples"):
                    scores = -model.score_samples(X)
                else:
                    scores = np.zeros(X.shape[0])

                spread = np.std(scores)
                print(f"{name} → Anomaly Score Std: {spread:.4f}")
                results.append({"Model": name, "Metric": "Anomaly Spread", "Score": spread})

        except Exception as e:
            print(f" {name} failed: {e}")

    if not results:
        print("No valid models evaluated successfully.")
        return None, None

    results_df = pd.DataFrame(results)
    best_model_row = results_df.sort_values(by="Score", ascending=False).iloc[0]
    best_model_name = best_model_row["Model"]
    best_score = best_model_row["Score"]

    print("\n=== Model Evaluation Summary ===")
    print(results_df)
    print(f"\n🏆 Best Model: {best_model_name} (Score: {best_score:.4f})")

    return best_model_name, results_df