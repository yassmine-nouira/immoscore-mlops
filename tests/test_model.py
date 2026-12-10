import json

import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error

with open("reports/metrics.json", encoding="utf-8") as f:
    m = json.load(f)
with open("params.yaml", encoding="utf-8") as f:
    p = yaml.safe_load(f)["promotion"]


def rmse(d):
    return mean_squared_error(d.reel, d.prevu) ** 0.5


def test_non_regression():
    assert m["rmse_test"] <= p["rmse_max"]


def test_erreur_uniforme():
    pr = pd.read_csv("reports/predictions.csv")
    bas = pr.reel <= pr.reel.quantile(0.25)   # le quartile le moins cher
    assert rmse(pr[bas]) <= p["ratio_quartile_max"] * rmse(pr)
