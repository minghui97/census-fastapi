from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from main import app

client = TestClient(app)
data = Path(__file__).resolve().parents[1] / "data" / "census.csv"
inputs = pd.read_csv(data).drop(columns="salary")


def test_greeting():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census classification exercise."
    }


def test_lower_band():
    response = client.post("/model", json=inputs.loc[398].to_dict())
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_upper_band():
    response = client.post("/model", json=inputs.loc[68].to_dict())
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_refuse_label():
    payload = inputs.loc[68].to_dict()
    response = client.post("/model", json={**payload, "salary": ">50K"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "salary"]


def test_schema_matches_csv():
    schema = app.openapi()["components"]["schemas"]["Record"]
    assert set(schema["required"]) == set(inputs.columns)
    assert schema["examples"] == [inputs.loc[0].to_dict()]
