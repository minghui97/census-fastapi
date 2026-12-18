"""Train once and export keyed holdout predictions for independent review."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from starter.ml.data import process_data, split
from starter.ml.model import (compute_model_metrics, inference, save_model,
                              slice_metrics, train_model)

ROOT = Path(__file__).resolve().parents[1]


def train(output):
    rows = pd.read_csv(ROOT / "data/census.csv")
    train_rows, test = split(rows)
    print("training", len(train_rows), "test", len(test))
    x, y, encoder, lb = process_data(train_rows, label="salary")
    xt, yt, _, _ = process_data(test, label="salary", training=False,
                                encoder=encoder, lb=lb)
    print("input", x.shape, x.dtype, "classes", lb.classes_)
    start = perf_counter()
    tree = DecisionTreeClassifier(max_depth=3, random_state=23).fit(x, y)
    print("tree fit seconds", perf_counter() - start)
    start = perf_counter()
    forest = train_model(x, y)
    print("forest fit seconds", perf_counter() - start)
    print("forest nodes", sum(t.tree_.node_count for t in forest.estimators_))
    target = ROOT / "model"
    target.mkdir(exist_ok=True)
    save_model(target / "census.joblib", forest, encoder, lb)

    result = test[["education"]].copy()
    result["truth"] = yt
    for key, model in [("baseline", tree), ("prediction", forest)]:
        result[key] = inference(model, xt)
        result[key + "_score"] = model.predict_proba(xt)[:, 1]
        metrics = compute_model_metrics(yt, result[key])
        print(key, "precision recall f1", *metrics)
    table = slice_metrics(result, "education")
    report = table.to_string(index=False, na_rep="NA", float_format="%.6f")
    print(report)
    (ROOT / "slice_output.txt").write_text(report + "\n", encoding="utf-8")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        result.to_csv(output / "holdout.csv", index_label="row")
        train_rows.index.to_series().to_csv(output / "train.csv", index=False,
                                            header=["row"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    train(parser.parse_args().evidence)
