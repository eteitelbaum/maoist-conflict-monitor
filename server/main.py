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
from deaths import CHECK_AT, IN_SCOPE, DeathCounter

HERE = Path(__file__).resolve().parent
FLAG_STATS = json.loads((HERE / "flag_stats.json").read_text())
MAX_REPORTS = 50
DEATHS_INFO = {
    "base_model": "google/flan-t5-large",
    "scope": "reports where the action-type model finds an armed assault or a bombing; others get 0",
    "prompt": "How many people were killed? Answer with only a number.\\n\\n<report>",
    "test_metrics": {"incidents": 859, "mae": 0.156, "exact": 0.950, "within_1": 0.978},
    "test_by_deaths": {"0": {"n": 319, "exact": 0.981}, "1": {"n": 325, "exact": 0.966},
                       "2": {"n": 102, "exact": 0.951}, "3-5": {"n": 75, "exact": 0.867},
                       "6+": {"n": 38, "exact": 0.711}},
    "check_rule": f"count {CHECK_AT} or more is flagged for checking (an LLM check is to come)",
}
models = {}
death_counter = {}


@asynccontextmanager
async def lifespan(app):
    models.update(load_all())
    death_counter["t5"] = DeathCounter()
    yield
    models.clear()
    death_counter.clear()


app = FastAPI(
    title="Maoist Conflict Monitor: incident coder",
    description="Codes a report of an incident in India's Maoist insurgency: who acted "
                "(perpetrator), what they did (action type), against whom (target type) and how "
                "many died, with probabilities and a low-confidence flag. ConfliBERT models fine-tuned on "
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


class Deaths(BaseModel):
    count: int = Field(description="Deaths reported: Flan-T5's count when an armed assault or bombing "
                                   "was found, else 0.")
    estimated: bool = Field(description="True when the model counted (an armed assault or bombing was "
                                        "found); False when no attack was found and the count is set to 0.")
    t5_count: int | None = Field(description="Flan-T5's count (null when not estimated).")
    t5_raw: str | None = Field(description="Flan-T5's raw answer.")
    check: bool = Field(description=f"True when the count is {CHECK_AT} or more: Flan-T5 is least accurate "
                                    "there (71% exact at 6+ on the test set). An LLM check is to come.")


class Coding(BaseModel):
    perpetrator: Perpetrator
    action_type: MultiLabel
    target_type: MultiLabel
    deaths: Deaths
    low_confidence: bool = Field(description="True when any of the three classifiers is low confidence.")


class ClassifyResponse(BaseModel):
    results: list[Coding] = Field(description="One coding per report, in the order sent.")


@app.get("/health")
def health():
    """Is the server up, and are the models loaded?"""
    ready = len(models) == 3 and "t5" in death_counter
    return {"status": "ok" if ready else "loading", "models": sorted(models) + sorted(death_counter)}


@app.get("/model-info")
def model_info():
    """Each model: source, decision rule, held-out test scores (ours and the paper's),
    F1 for each label, and how the low-confidence flag did on the test set."""
    info = {task: {**m.info(), "low_confidence_on_test_set": FLAG_STATS[task]}
            for task, m in models.items()}
    info["deaths"] = DEATHS_INFO | {"source": death_counter["t5"].source}
    return info


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    """Code one or more incident reports."""
    out = {task: m.predict(request.reports) for task, m in models.items()}
    # deaths only where the action-type model finds an armed assault or a bombing (T5's training scope)
    attack = [i for i, a in enumerate(out["action_type"]) if IN_SCOPE & set(a["labels"])]
    counts = dict(zip(attack, death_counter["t5"].count([request.reports[i] for i in attack])))
    results = []
    for i in range(len(request.reports)):
        coding = {task: out[task][i] for task in out}
        coding["low_confidence"] = any(c["low_confidence"] for c in coding.values())
        if i in counts:
            n, raw, _ = counts[i]
            coding["deaths"] = {"count": n, "estimated": True, "t5_count": n, "t5_raw": raw,
                                "check": n >= CHECK_AT}
        else:
            coding["deaths"] = {"count": 0, "estimated": False, "t5_count": None, "t5_raw": None,
                                "check": False}
        results.append(coding)
    return {"results": results}
