from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ENTREE = Path("data/processed/dataset.csv")
SORTIE = Path("data/split")
CIBLE = "SalePrice"


def main():
    with open("params.yaml", encoding="utf-8") as f:
        p = yaml.safe_load(f)["split"]

    df = pd.read_csv(ENTREE)
    X = df.drop(columns=[CIBLE])
    y = df[CIBLE]

    bins = pd.qcut(y, q=p["n_bins"], labels=False, duplicates="drop")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=p["test_size"],
        stratify=bins,
        random_state=p["seed"],
    )

    SORTIE.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(SORTIE / "X_train.csv", index=False)
    X_test.to_csv(SORTIE / "X_test.csv", index=False)
    y_train.to_csv(SORTIE / "y_train.csv", index=False)
    y_test.to_csv(SORTIE / "y_test.csv", index=False)


if __name__ == "__main__":
    main()
