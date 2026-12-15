"""Tests for the server. Run from the repository root:  pytest server/tests
The models load once for the whole file (from the Hub, or SATP_MODEL_DIR)."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_deaths import DailyLimit  # noqa: E402
from main import MAX_REPORTS, app, death_counter  # noqa: E402

ARREST = ("Police arrested a Communist Party of India-Maoist (CPI-Maoist) cadre and recovered "
          "explosives from his house in Gaya District.")
KILLING = ("CPI-Maoist cadres shot dead a villager, suspecting him to be a Police informer, "
           "in Gadchiroli District.")


BIG = ("CPI-Maoist cadres ambushed a Central Reserve Police Force (CRPF) patrol and killed 12 troopers "
       "in Sukma District.")


class FakeLLM:
    """Stands in for the LLM: no network calls in the tests."""
    model, provider = "fake", "none"

    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, 0

    def count(self, text):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer, f'{{"fatalities": {self.answer}}}'

    def judge(self, text):  # as the incident filter: self.answer is (incident, kind)
        self.calls += 1
        if self.error:
            raise self.error
        return (*self.answer, "raw")


class PaymentRequired(Exception):
    class response:  # noqa: N801 -- shaped like huggingface_hub's HTTP errors
        status_code = 402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def no_real_llm(client, tmp_path):
    """Every test starts with no LLM and a fresh daily limit, whatever HF_TOKEN is set."""
    death_counter["llm"] = death_counter["relevance"] = None
    death_counter["limit"] = DailyLimit(limit=10, path=tmp_path / "usage.json")


def classify(client, reports):
    r = client.post("/classify", json={"reports": reports})
    assert r.status_code == 200, r.text
    return r.json()["results"]


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "models": ["action_type", "perpetrator", "target_type", "t5"],
                    "llm": False}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert set(info) == {"perpetrator", "action_type", "target_type", "deaths", "relevance"}
    assert info["deaths"]["test_metrics"]["mae"] == pytest.approx(0.156)
    assert info["deaths"]["llm_step"]["enabled"] is False
    assert info["deaths"]["llm_step"]["daily_limit"] == {"limit": 10, "used_today": 0}
    assert info["perpetrator"]["labels"] == ["Security", "Maoist", "Unknown"]
    assert info["target_type"]["threshold"] == pytest.approx(0.40)
    for task in (info[t] for t in ("perpetrator", "action_type", "target_type")):
        assert task["test_metrics"] and task["paper_test_metrics"]
        assert 0 < task["low_confidence_on_test_set"]["share_flagged"] < 1


def test_arrest(client):
    [res] = classify(client, [ARREST])
    assert res["perpetrator"]["label"] == "Security"
    assert "arrest" in res["action_type"]["labels"]
    assert "maoist" in res["target_type"]["labels"]


def test_killing_of_civilian(client):
    [res] = classify(client, [KILLING])
    assert res["perpetrator"]["label"] == "Maoist"
    assert "armed_assault" in res["action_type"]["labels"]
    assert "civilians" in res["target_type"]["labels"]


def test_shape_and_order(client):
    results = classify(client, [ARREST, KILLING, ARREST])
    assert [r["perpetrator"]["label"] for r in results] == ["Security", "Maoist", "Security"]
    res = results[0]
    assert sum(res["perpetrator"]["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    for task in ("action_type", "target_type"):
        assert all(0 <= p <= 1 for p in res[task]["probabilities"].values())
        assert set(res[task]["close_calls"]) <= set(res[task]["probabilities"])
    assert res["low_confidence"] == any(res[t]["low_confidence"]
                                        for t in ("perpetrator", "action_type", "target_type"))
    for r in results:  # no LLM: the action rule
        assert r["relevance"] == {"incident": bool(r["action_type"]["labels"]), "source": "action_rule",
                                  "kind": None, "action_rule": bool(r["action_type"]["labels"]),
                                  "llm_status": "no_token"}
        assert r["incident"] == r["relevance"]["incident"]


def test_same_answer_alone_or_in_a_batch(client):
    # padding in a batch must not change a report's probabilities
    alone = classify(client, [KILLING])[0]
    batched = classify(client, [ARREST + " " + ARREST, KILLING])[1]
    for task in ("perpetrator", "action_type", "target_type"):
        for lab, p in alone[task]["probabilities"].items():
            assert batched[task]["probabilities"][lab] == pytest.approx(p, abs=1e-3)


@pytest.mark.parametrize("body", [
    {},                                          # no reports field
    {"text": ARREST},                            # wrong field name
    {"reports": ARREST},                         # a string, not a list
    {"reports": []},                             # empty list
    {"reports": ["Maoists"]},                    # too short
    {"reports": [" " * 50]},                     # only spaces
    {"reports": [12345678901234567890]},         # not text
    {"reports": ["x" * 10001]},                  # too long
    {"reports": [ARREST] * (MAX_REPORTS + 1)},   # too many
])
def test_bad_requests_get_422(client, body):
    assert client.post("/classify", json=body).status_code == 422


def test_deaths_counted_for_an_attack(client):
    death_counter["llm"] = llm = FakeLLM(answer=99)
    [res] = classify(client, [KILLING])
    d = res["deaths"]
    assert d["estimated"] and d["count"] == d["t5_count"] == 1 and not d["check"]
    assert d["source"] == "t5" and d["llm_status"] == "not_needed" and llm.calls == 0


def test_no_deaths_estimate_without_an_attack(client):
    [res] = classify(client, [ARREST])
    assert res["deaths"] == {"count": 0, "estimated": False, "source": "none", "t5_count": None,
                             "t5_raw": None, "llm_count": None, "llm_raw": None,
                             "llm_status": "not_needed", "check": False}


def test_large_count_without_llm_is_flagged(client):
    [res] = classify(client, [BIG])
    d = res["deaths"]
    assert d["count"] == d["t5_count"] == 12 and d["source"] == "t5"
    assert d["llm_status"] == "no_token" and d["check"]


def test_llm_agrees(client):
    death_counter["llm"] = FakeLLM(answer=12)
    [res] = classify(client, [BIG])
    d = res["deaths"]
    assert d["count"] == d["llm_count"] == 12 and d["source"] == "llm"
    assert d["llm_status"] == "answered" and not d["check"]


def test_llm_disagrees_its_count_is_used_and_flagged(client):
    death_counter["llm"] = FakeLLM(answer=13)
    [res] = classify(client, [BIG])
    d = res["deaths"]
    assert d["count"] == 13 and d["t5_count"] == 12 and d["source"] == "llm" and d["check"]


@pytest.mark.parametrize("error, status", [(PaymentRequired(), "out_of_credit"),
                                           (TimeoutError(), "error")])
def test_llm_failure_falls_back_to_t5(client, error, status):
    death_counter["llm"] = llm = FakeLLM(error=error)
    results = classify(client, [BIG, BIG, KILLING])
    for d in (r["deaths"] for r in results[:2]):
        assert d["count"] == 12 and d["source"] == "t5" and d["llm_status"] == status and d["check"]
    assert results[2]["deaths"]["llm_status"] == "not_needed"
    assert llm.calls == 1  # after a failure, the rest of the request skips the LLM


def test_daily_limit(client, tmp_path):
    death_counter["llm"] = llm = FakeLLM(answer=12)
    death_counter["limit"] = DailyLimit(limit=2, path=tmp_path / "limit.json")
    statuses = [r["deaths"]["llm_status"] for r in classify(client, [BIG] * 3)]
    assert statuses == ["answered", "answered", "daily_limit"] and llm.calls == 2
    # the day's count survives a restart
    assert DailyLimit(limit=2, path=tmp_path / "limit.json").take() is False


def test_incident_filter_answer_is_used(client):
    death_counter["relevance"] = rel = FakeLLM(answer=(False, "statistics"))
    [res] = classify(client, [ARREST])
    assert res["relevance"]["action_rule"] and res["relevance"]["llm_status"] == "answered"
    assert res["incident"] is False and res["relevance"]["source"] == "llm"
    assert res["relevance"]["kind"] == "statistics" and rel.calls == 1
    assert res["perpetrator"]["label"] == "Security"  # the other steps run either way


def test_incident_filter_unreadable_falls_back(client):
    death_counter["relevance"] = FakeLLM(answer=(None, None))
    [res] = classify(client, [ARREST])
    assert res["relevance"]["llm_status"] == "unreadable" and res["relevance"]["source"] == "action_rule"
    assert res["incident"] is True


def test_incident_filter_and_deaths_step_are_separate(client):
    death_counter["relevance"] = rel = FakeLLM(error=PaymentRequired())
    death_counter["llm"] = FakeLLM(answer=12)
    [res] = classify(client, [BIG])
    assert res["relevance"]["llm_status"] == "out_of_credit" and res["incident"] is True
    assert res["deaths"]["llm_status"] == "answered" and res["deaths"]["count"] == 12
    assert rel.calls == 1
