"""Train and evaluate the Census classifier."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support


def train_model(X_train, y_train):
    return RandomForestClassifier(
        n_estimators=80, max_depth=16, min_samples_leaf=3,
        random_state=23, n_jobs=1
    ).fit(X_train, y_train)


def inference(model, X):
    return model.predict(X)


def compute_model_metrics(y, preds):
    scores = precision_recall_fscore_support(
        y, preds, average="binary", zero_division=np.nan
    )
    return scores[:3]


def slice_metrics(frame, column):
    """Use the same predictions for every slice and retain undefined rates."""
    rows = []
    for value, group in frame.groupby(column):
        y, pred = group.truth, group.prediction
        p, r, f = compute_model_metrics(y, pred)
        rows.append([value, len(y), y.sum(), pred.sum(), (y * pred).sum(),
                     p, r, f])
    return pd.DataFrame(rows, columns=[
        column, "n", "actual", "predicted", "tp", "precision", "recall", "f1"
    ])


def save_model(path, model, encoder, lb):
    joblib.dump((model, encoder, lb), path, compress=3)


def load_model(path):
    return joblib.load(path)
