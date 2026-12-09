import pickle
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression

SPLIT = Path("data/split")
SORTIE = Path("models/model.pkl")


def main():
    X_train = pd.read_csv(SPLIT / "X_train.csv")
    y_train = pd.read_csv(SPLIT / "y_train.csv").iloc[:, 0]

    modele = LinearRegression()
    modele.fit(X_train, y_train)

    SORTIE.parent.mkdir(parents=True, exist_ok=True)

    with open(SORTIE, "wb") as f:
        pickle.dump(modele, f)


if __name__ == "__main__":
    main()
