import json
import pickle
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error, r2_score

MODELE = Path("models/model.pkl")
SPLIT = Path("data/split")
SORTIE = Path("reports/metrics.json")
PREDICTIONS = Path("reports/predictions.csv")


def rmse(y_vrai, y_prevu):
    return float(np.sqrt(mean_squared_error(y_vrai, y_prevu)))


def main():
    with open(MODELE, "rb") as f:
        modele = pickle.load(f)

    X_train = pd.read_csv(SPLIT / "X_train.csv")
    y_train = pd.read_csv(SPLIT / "y_train.csv").iloc[:, 0]
    X_test = pd.read_csv(SPLIT / "X_test.csv")
    y_test = pd.read_csv(SPLIT / "y_test.csv").iloc[:, 0]

    pred_train = modele.predict(X_train)
    pred_test = modele.predict(X_test)

    metriques = {
        "rmse_train": rmse(y_train, pred_train),
        "rmse_test": rmse(y_test, pred_test),
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_test": float(r2_score(y_test, pred_test)),
    }

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(metriques, indent=2), encoding="utf-8")
    pd.DataFrame({"reel": y_test.values, "prevu": pred_test}).to_csv(
        PREDICTIONS, index=False
    )

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    with mlflow.start_run():
        mlflow.log_params({
            **params["process"],
            **params["split"],
            "model": params["train"]["model"],
            "train_seed": params["train"]["seed"],
        })
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(
            modele,
            name="model",
            registered_model_name="immoscore-price-estimator",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        mlflow.set_tag("git_commit", sha)
        mlflow.log_artifact("dvc.lock")

    print(json.dumps(metriques, indent=2))


if __name__ == "__main__":
    main()
