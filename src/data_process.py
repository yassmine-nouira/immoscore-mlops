from pathlib import Path
import pandas as pd
import yaml

ENTREE = Path("data/raw/data.csv")
SORTIE = Path("data/processed/dataset.csv")
CIBLE = "SalePrice"


def charger_params():
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["process"]


def preparer(df, seuil):
    df = df.select_dtypes(include="number").dropna()
    corr = df.corr()[CIBLE].abs()
    colonnes = corr[corr > seuil].index.tolist()
    return df[colonnes]


def main():
    p = charger_params()
    df = pd.read_csv(ENTREE)
    resultat = preparer(df, p["corr_threshold"])
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    resultat.to_csv(SORTIE, index=False)
    print(f"{resultat.shape[0]} lignes, {resultat.shape[1]} colonnes")


if __name__ == "__main__":
    main()
