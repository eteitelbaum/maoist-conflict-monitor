"""Tests for the server. Run from the repository root:  pytest server/tests
The models load once for the whole file (from the Hub, or SATP_MODEL_DIR)."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import MAX_REPORTS, app  # noqa: E402

ARREST = ("Police arrested a Communist Party of India-Maoist (CPI-Maoist) cadre and recovered "
          "explosives from his house in Gaya District.")
KILLING = ("CPI-Maoist cadres shot dead a villager, suspecting him to be a Police informer, "
           "in Gadchiroli District.")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def classify(client, reports):
    r = client.post("/classify", json={"reports": reports})
    assert r.status_code == 200, r.text
    return r.json()["results"]


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "models": ["action_type", "perpetrator", "target_type", "t5"]}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert set(info) == {"perpetrator", "action_type", "target_type", "deaths"}
    assert info["deaths"]["test_metrics"]["mae"] == pytest.approx(0.156)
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
    [res] = classify(client, [KILLING])
    d = res["deaths"]
    assert d["estimated"] and d["count"] == d["t5_count"] == 1 and not d["check"]


def test_no_deaths_estimate_without_an_attack(client):
    [res] = classify(client, [ARREST])
    assert res["deaths"] == {"count": 0, "estimated": False, "t5_count": None, "t5_raw": None, "check": False}


def test_large_count_is_flagged(client):
    [res] = classify(client, ["CPI-Maoist cadres ambushed a Central Reserve Police Force (CRPF) patrol and "
                              "killed 12 troopers in Sukma District."])
    assert res["deaths"]["count"] == 12 and res["deaths"]["check"]
