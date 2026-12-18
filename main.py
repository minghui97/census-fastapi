"""Expose one-record inference using the CSV's public field names."""
from pathlib import Path

from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import process_data
from starter.ml.model import inference, load_model

EXAMPLE = {
    "age": 39, "workclass": "State-gov", "fnlgt": 77516,
    "education": "Bachelors", "education-num": 13,
    "marital-status": "Never-married", "occupation": "Adm-clerical",
    "relationship": "Not-in-family", "race": "White", "sex": "Male",
    "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,
    "native-country": "United-States"
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True,
                              json_schema_extra={"examples": [EXAMPLE]})
    age: int = Field(gt=0)
    workclass: str
    fnlgt: int = Field(gt=0)
    education: str
    education_num: int = Field(alias="education-num", ge=1, le=16)
    marital_status: str = Field(alias="marital-status")
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(alias="capital-gain", ge=0)
    capital_loss: int = Field(alias="capital-loss", ge=0)
    hours: int = Field(alias="hours-per-week", ge=1, le=99)
    native_country: str = Field(alias="native-country")


app = FastAPI(title="Census salary classification", version="1.0.0")
model, encoder, labels = load_model(
    Path(__file__).resolve().parent / "model" / "census.joblib"
)


@app.get("/")
def welcome() -> dict[str, str]:
    return {"message": "Welcome to the Census classification exercise."}


@app.post("/model")
def predict(record: Record) -> dict[str, str]:
    row = pd.DataFrame([record.model_dump(by_alias=True)])
    x, _, _, _ = process_data(row, training=False, encoder=encoder, lb=labels)
    salary = labels.inverse_transform(inference(model, x))[0]
    return {"prediction": salary}
