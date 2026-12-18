"""Print both the HTTP status and prediction from a running service."""
import argparse
from pathlib import Path

import pandas as pd
import requests


def query(base_url, row):
    path = Path(__file__).resolve().parent / "data" / "census.csv"
    features = pd.read_csv(path).drop(columns="salary").loc[row].to_dict()
    response = requests.post(f"{base_url.rstrip('/')}/model", json=features,
                             timeout=30)
    print("HTTP", response.status_code)
    response.raise_for_status()
    print("Prediction", response.json()["prediction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--row", type=int, default=68)
    args = parser.parse_args()
    query(args.base_url, args.row)
