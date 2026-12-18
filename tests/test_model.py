import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from starter.ml.data import CATEGORIES, NUMBERS, process_data, split
from starter.ml.model import (compute_model_metrics, inference, load_model,
                              save_model, slice_metrics, train_model)


def small_sample():
    features = {name: [1, 2] * 10 for name in NUMBERS}
    features.update({name: ["a", "b"] * 10 for name in CATEGORIES})
    return pd.DataFrame(dict(features, salary=["<=50K", ">50K"] * 10))


def test_identical_inputs_stay_together():
    data = small_sample()
    data.loc[0, "salary"] = ">50K"
    train, test = split(data)
    assert len(train) + len(test) == len(data)
    assert set(train.age).isdisjoint(test.age)


def test_unknown_level_keeps_width():
    data = small_sample()
    x, y, encoder, lb = process_data(data, label="salary")
    record = data.iloc[[0]].drop(columns="salary").assign(workclass="other")
    xt, yt, _, _ = process_data(record, training=False, encoder=encoder, lb=lb)
    assert xt.shape == (1, x.shape[1])
    assert xt[0, 6:8].tolist() == [0, 0]
    assert not yt.size
    assert y.tolist() == [0, 1] * 10


def test_reload(tmp_path):
    x, y, encoder, lb = process_data(small_sample(), label="salary")
    clf = train_model(x, y)
    assert isinstance(clf, RandomForestClassifier)
    path = tmp_path / "model.joblib"
    save_model(path, clf, encoder, lb)
    restored, _, labels = load_model(path)
    pred = inference(restored, x)
    np.testing.assert_array_equal(labels.inverse_transform(pred),
                                  small_sample().salary)


def test_scores():
    result = compute_model_metrics([1, 0, 1, 1], [1, 1, 0, 0])
    np.testing.assert_allclose(result, [.5, 1 / 3, .4])


def test_undefined_slice():
    sample = pd.DataFrame({"education": ["A", "B"], "truth": [0, 1],
                           "prediction": [0, 0]})
    table = slice_metrics(sample, "education").set_index("education")
    assert np.isnan(table.loc["A", "recall"])
    assert table.loc["B", "recall"] == 0
    assert table.loc["B", "n"] == 1
