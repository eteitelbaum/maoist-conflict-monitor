"""FastAPI server for the Maoist Conflict Monitor: codes SATP-style incident reports.

Run from the repository root:
    uvicorn main:app --app-dir server            (docs at http://127.0.0.1:8000/docs)
The classifiers and the deaths model download from the Hugging Face Hub the first time
(cached afterwards) and load once, at startup. With HF_TOKEN set, death counts of 3 or
more also go to an LLM through Hugging Face Inference Providers (see llm_deaths.py).
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from classifiers import load_all
from deaths import CHECK_AT, IN_SCOPE, DeathCounter
from llm_deaths import DailyLimit, LLMCounter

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
    "llm_step": {
        "rule": f"when Flan-T5 counts {CHECK_AT} or more, an LLM counts again and its count is used",
        "prompt": "the paper's L4 prompt (instruction and nine examples), as chat turns",
        "validation_mae": {"t5_alone": 0.248, "with_llm": 0.079},
        "test_metrics_with_llm": {"incidents": 859, "mae": 0.104, "exact": 0.959, "within_1": 0.983},
        "test_by_deaths_with_llm": {"0": {"n": 319, "exact": 0.984}, "1": {"n": 325, "exact": 0.966},
                                    "2": {"n": 102, "exact": 0.951}, "3-5": {"n": 75, "exact": 0.893},
                                    "6+": {"n": 38, "exact": 0.842}},
        "share_sent_to_llm_on_test": 0.130,
        "disagreements_on_test": {"of_reports_sent": 0.134, "llm_right": 10, "t5_right": 2, "neither": 3},
    },
    "check_rule": f"flagged when Flan-T5 counts {CHECK_AT} or more and the LLM disagrees or could not be asked",
}
models = {}
death_counter = {}
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    models.update(load_all())
    death_counter["t5"] = DeathCounter()
    token = os.environ.get("HF_TOKEN")  # only an explicit token turns the LLM step on
    death_counter["llm"] = LLMCounter(token=token) if token else None
    death_counter["limit"] = DailyLimit()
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


LLM_STATUS = ("not_needed", "answered", "no_token", "daily_limit", "out_of_credit", "error")


class Deaths(BaseModel):
    count: int = Field(description="Deaths reported: the LLM's count when it was asked and answered, "
                                   "else Flan-T5's when an armed assault or bombing was found, else 0.")
    estimated: bool = Field(description="True when the models counted (an armed assault or bombing was "
                                        "found); False when no attack was found and the count is set to 0.")
    source: Literal["llm", "t5", "none"] = Field(description="Which model's count is used.")
    t5_count: int | None = Field(description="Flan-T5's count (null when not estimated).")
    t5_raw: str | None = Field(description="Flan-T5's raw answer.")
    llm_count: int | None = Field(description=f"The LLM's count, when Flan-T5 counted {CHECK_AT} or more "
                                              "and the LLM answered.")
    llm_raw: str | None = Field(description="The LLM's raw answer.")
    llm_status: Literal[LLM_STATUS] = Field(
        description=f"not_needed (Flan-T5 counted under {CHECK_AT}, or no attack), answered, or why the "
                    "LLM was not used: no_token, daily_limit, out_of_credit or error.")
    check: bool = Field(description=f"True when Flan-T5 counted {CHECK_AT} or more and the LLM disagreed "
                                    "or could not be asked. On the test set the count was right about 70% "
                                    "of the time when they disagreed, 93% when they agreed.")


class Coding(BaseModel):
    perpetrator: Perpetrator
    action_type: MultiLabel
    target_type: MultiLabel
    deaths: Deaths
    low_confidence: bool = Field(description="True when any of the three classifiers is low confidence.")
    incident: bool = Field(description="True when the action-type model finds at least one action. A "
                                       "stopgap relevance filter: SATP entries with no action are mostly "
                                       "not incidents (statements, posters, court news), and the app's map "
                                       "leaves them out.")


class ClassifyResponse(BaseModel):
    results: list[Coding] = Field(description="One coding per report, in the order sent.")


@app.get("/health")
def health():
    """Is the server up, and are the models loaded?"""
    ready = len(models) == 3 and "t5" in death_counter
    return {"status": "ok" if ready else "loading", "models": sorted(models) + ["t5"] * ready,
            "llm": death_counter.get("llm") is not None}


@app.get("/model-info")
def model_info():
    """Each model: source, decision rule, held-out test scores (ours and the paper's),
    F1 for each label, and how the low-confidence flag did on the test set."""
    info = {task: {**m.info(), "low_confidence_on_test_set": FLAG_STATS[task]}
            for task, m in models.items()}
    llm = death_counter["llm"]
    info["deaths"] = DEATHS_INFO | {"source": death_counter["t5"].source}
    info["deaths"]["llm_step"] = DEATHS_INFO["llm_step"] | {
        "enabled": llm is not None,
        "model": llm.model if llm else None, "provider": llm.provider if llm else None,
        "daily_limit": death_counter["limit"].status()}
    return info


def second_opinions(texts):
    """(count, raw, status) from the LLM for each text. Calls go one at a time (providers
    rate-limit bursts); after an error, the rest of the request skips the LLM."""
    llm, limit, stop, out = death_counter["llm"], death_counter["limit"], None, []
    for text in texts:
        if llm is None:
            out.append((None, None, "no_token"))
        elif stop:
            out.append((None, None, stop))
        elif not limit.take():
            out.append((None, None, "daily_limit"))
        else:
            try:
                n, raw = llm.count(text)
                out.append((n, raw, "answered"))
            except Exception as e:  # noqa: BLE001 -- any failure falls back to Flan-T5
                code = getattr(getattr(e, "response", None), "status_code", None)
                stop = "out_of_credit" if code == 402 else "error"
                log.warning("LLM deaths step failed (%s): %s", code, type(e).__name__)
                out.append((None, None, stop))
    return out


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest):
    """Code one or more incident reports."""
    out = {task: m.predict(request.reports) for task, m in models.items()}
    # deaths only where the action-type model finds an armed assault or a bombing (T5's training scope)
    attack = [i for i, a in enumerate(out["action_type"]) if IN_SCOPE & set(a["labels"])]
    counts = dict(zip(attack, death_counter["t5"].count([request.reports[i] for i in attack])))
    big = [i for i in attack if counts[i][0] >= CHECK_AT]
    second = dict(zip(big, second_opinions([request.reports[i] for i in big])))
    results = []
    for i in range(len(request.reports)):
        coding = {task: out[task][i] for task in out}
        coding["low_confidence"] = any(c["low_confidence"] for c in coding.values())
        coding["incident"] = bool(coding["action_type"]["labels"])
        if i in counts:
            n, raw, _ = counts[i]
            llm_n, llm_raw, status = second.get(i, (None, None, "not_needed"))
            answered = status == "answered"
            coding["deaths"] = {"count": llm_n if answered else n, "estimated": True,
                                "source": "llm" if answered else "t5",
                                "t5_count": n, "t5_raw": raw, "llm_count": llm_n, "llm_raw": llm_raw,
                                "llm_status": status,
                                "check": i in second and not (answered and llm_n == n)}
        else:
            coding["deaths"] = {"count": 0, "estimated": False, "source": "none", "t5_count": None,
                                "t5_raw": None, "llm_count": None, "llm_raw": None,
                                "llm_status": "not_needed", "check": False}
        results.append(coding)
    return {"results": results}
