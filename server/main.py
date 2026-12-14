"""FastAPI server for the Maoist Conflict Monitor: codes SATP-style incident reports.

Run from the repository root:
    uvicorn main:app --app-dir server            (docs at http://127.0.0.1:8000/docs)
The three classifiers download from the Hugging Face Hub the first time (about 1.3 GB,
cached afterwards) and load once, at startup.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from classifiers import load_all

HERE = Path(__file__).resolve().parent
FLAG_STATS = json.loads((HERE / "flag_stats.json").read_text())
MAX_REPORTS = 50
models = {}


@asynccontextmanager
async def lifespan(app):
    models.update(load_all())
    yield
    models.clear()


app = FastAPI(
    title="Maoist Conflict Monitor: incident coder",
    description="Codes a report of an incident in India's Maoist insurgency: who acted "
                "(perpetrator), what they did (action type) and against whom (target type), "
                "with probabilities and a low-confidence flag. ConfliBERT models fine-tuned on "
                "South Asia Terrorism Portal (SATP) summaries, 2005-2016.",
    version="0.1.0",
    lifespan=lifespan,
)

ReportText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=10000)]

EXAMPLE = ("Security Forces (SFs) killed two Communist Party of India-Maoist (CPI-Maoist) "
           "cadres in an encounter in the forests of Bijapur District.")


class ClassifyRequest(BaseModel):
    """One to 50 incident reports in English, each 20 to 10,000 characters after trimming spaces."""
    reports: list[ReportText] = Field(min_length=1, max_length=MAX_REPORTS, examples=[[EXAMPLE]])


class Perpetrator(BaseModel):
    label: str = Field(description="The most likely perpetrator: Security, Maoist or Unknown.")
    probabilities: dict[str, float] = Field(description="Probability of each perpetrator; they sum to 1.")
    low_confidence: bool = Field(description="True when the top probability is below 0.8.")


class MultiLabel(BaseModel):
    labels: list[str] = Field(description="Every label whose probability passes the threshold "
                                          "(an incident can have several, or none).")
    probabilities: dict[str, float] = Field(description="Probability of each label, judged on its "
                                                        "own; they need not sum to 1.")
    close_calls: list[str] = Field(description="Labels whose probability is within 0.2 of the threshold.")
    low_confidence: bool = Field(description="True when there is a close call or no label passes.")


class Coding(BaseModel):
    perpetrator: Perpetrator
    action_type: MultiLabel
    target_type: MultiLabel
    deaths: int | None = Field(None, description="Not yet available (to come: Flan-T5, with an "
                                                 "LLM check at 3 or more).")
    low_confidence: bool = Field(description="True when any of the three is low confidence.")


class ClassifyResponse(BaseModel):
    results: list[Coding] = Field(description="One coding per report, in the order sent.")


@app.get("/health")
def health():
    """Is the server up, and are the models loaded?"""
    return {"status": "ok" if len(models) == 3 else "loading", "models": sorted(models)}


@app.get("/model-info")
def model_info():
    """Each model: source, decision rule, held-out test scores (ours and the paper's),
    F1 for each label, and how the low-confidence flag did on the test set."""
    return {task: {**m.info(), "low_confidence_on_test_set": FLAG_STATS[task]}
            for task, m in models.items()}


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    """Code one or more incident reports."""
    out = {task: m.predict(request.reports) for task, m in models.items()}
    results = []
    for i in range(len(request.reports)):
        coding = {task: out[task][i] for task in out}
        coding["low_confidence"] = any(c["low_confidence"] for c in coding.values())
        results.append(coding)
    return {"results": results}
