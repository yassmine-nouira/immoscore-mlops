import pickle
from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

SPLIT = Path("data/split")
SORTIE = Path("models/model.pkl")


def construire_modele(p):
    if p["model"] == "regression_lineaire":
        return LinearRegression()
    if p["model"] == "foret_aleatoire":
        return RandomForestRegressor(random_state=p["seed"])
    raise ValueError(f"Modèle inconnu : {p['model']}")


def main():
    with open("params.yaml", encoding="utf-8") as f:
        p = yaml.safe_load(f)["train"]
    X_train = pd.read_csv(SPLIT / "X_train.csv")
    y_train = pd.read_csv(SPLIT / "y_train.csv").iloc[:, 0]
    modele = construire_modele(p)
    modele.fit(X_train, y_train)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(SORTIE, "wb") as f:
        pickle.dump(modele, f)


if __name__ == "__main__":
    main()
