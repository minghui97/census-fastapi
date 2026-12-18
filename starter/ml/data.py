"""Keep the original feature order across CSV rows and API requests."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

CATEGORIES = ["workclass", "education", "marital-status", "occupation",
              "relationship", "race", "sex", "native-country"]
NUMBERS = ["age", "fnlgt", "education-num", "capital-gain", "capital-loss",
           "hours-per-week"]


def split(rows):
    groups = rows.groupby(NUMBERS + CATEGORIES, sort=False).ngroup()
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=23)
    train, test = next(splitter.split(rows, groups=groups))
    return rows.iloc[train], rows.iloc[test]


def process_data(X, categorical_features=CATEGORIES, label=None, training=True,
                 encoder=None, lb=None):
    """Fit on training rows only. Preserve the starter return contract."""
    categories = X[categorical_features]
    if training:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(categories)
        lb = LabelBinarizer().fit(X[label])
    y = lb.transform(X[label]).ravel() if label else np.array([])
    values = np.column_stack([X[NUMBERS], encoder.transform(categories)])
    return values, y, encoder, lb
