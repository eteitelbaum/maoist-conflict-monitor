"""Code the scraped 2017-2026 SATP entries with the app's server, for the map's model-coded side.

    python batch/code_entries.py ~/Documents/gw-code-satp/data/satp-scrape [--server http://localhost:8000]

Reads entries.csv (the scraped text) and entry_districts_2011.csv (from match_districts.py) in that
folder. Every entry is coded, placed or not, so a later change in placement needs no new run. The
server's answers are cached one line per entry in coded.jsonl in the same folder, outside the
repository, so a stopped run picks up where it left off (--limit N codes only N more, for a test).

Then it writes client/data/model_coded_2017_2026.csv: one row per entry placed in one 2011 district,
with the coded fields only, no text. Its label columns use the hand-coded file's names.

Incident filter (satp-data issue #7), a separate step: each entry also goes to Llama-3.3-70B with
the codebook's definition of an incident (server/llm_relevance.py, called from here directly, several
at a time, with answers cached in relevance_v<prompt version>.jsonl in the same folder). Columns:
  incident         1 or 0, what the map uses: Llama's answer, or the action rule where Llama gave none
  incident_source  llm or action_rule
  incident_kind    Llama's kind (incident, statement, statistics, policy, court, protest, ...)
  action_incident  the action rule: 1 when the action model found at least one action
Entries with incident 0 stay in the file, and the map leaves them out. The step runs when HF_TOKEN
is set (--no-relevance skips it and uses only the cached answers).

Run the server with SATP_LLM_DAILY_LIMIT high enough for the batch (about 1 in 9 entries goes to
the LLM). Entries whose LLM call failed keep Flan-T5's count and check=True; --retry-llm sends those
again.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "server"))
from llm_relevance import PROMPT_VERSION, LLMRelevance  # noqa: E402
OUT = REPO / "client" / "data" / "model_coded_2017_2026.csv"
CROSSWALK = REPO / "batch" / "district_crosswalk_satp_2011.csv"
BATCH = 50  # the server's limit per request
LLM_FAILED = {"no_token", "daily_limit", "out_of_credit", "error"}


def load_cache(path):
    cache = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            cache[row["entry_id"]] = row["coding"]  # a later line for the same entry wins
    return cache


def code(entries, cache_path, server, todo):
    with cache_path.open("a") as f:
        for start in range(0, len(todo), BATCH):
            ids = todo[start:start + BATCH]
            texts = [entries[i] for i in ids]
            r = requests.post(f"{server}/classify", json={"reports": texts}, timeout=900)
            r.raise_for_status()
            for i, coding in zip(ids, r.json()["results"]):
                f.write(json.dumps({"entry_id": i, "coding": coding}) + "\n")
            f.flush()
            print(f"coded {min(start + BATCH, len(todo))} of {len(todo)}", flush=True)


def judge_relevance(entries, path, todo, workers):
    """Llama's incident answer for each entry in todo, appended to the cache as it comes."""
    judge = LLMRelevance()

    def one(i):
        try:
            incident, kind, raw = judge.judge(entries[i])
        except Exception as e:  # noqa: BLE001 -- left out of the cache, so a rerun tries again
            return {"entry_id": i, "error": type(e).__name__}
        return {"entry_id": i, "incident": incident, "kind": kind, "raw": raw}

    failed = 0
    with path.open("a") as f, ThreadPoolExecutor(workers) as pool:
        for n, r in enumerate(pool.map(one, todo), 1):
            if "error" in r:
                failed += 1
            else:
                f.write(json.dumps(r) + "\n")
                f.flush()
            if n % 500 == 0 or n == len(todo):
                print(f"incident filter {n} of {len(todo)} ({failed} failed)", flush=True)


def row(entry_id, c):
    out = {"entry_id": entry_id,
           "action_incident": int(bool(c["action_type"]["labels"])),
           "perpetrator": c["perpetrator"]["label"],
           "perpetrator_prob": round(max(c["perpetrator"]["probabilities"].values()), 3)}
    for task in ("action_type", "target_type"):
        labels = c[task]["labels"]
        out.update({lab: int(lab in labels) for lab in c[task]["probabilities"]})
        out[f"{task}_labels"] = "|".join(labels)
    d = c["deaths"]
    out.update({"total_fatalities": d["count"], "deaths_estimated": d["estimated"],
                "deaths_source": d["source"], "llm_status": d["llm_status"], "t5_count": d["t5_count"], "llm_count": d["llm_count"],
                "deaths_check": d["check"],
                "low_confidence": c["low_confidence"],
                "perpetrator_low_conf": c["perpetrator"]["low_confidence"],
                "action_low_conf": c["action_type"]["low_confidence"],
                "target_low_conf": c["target_type"]["low_confidence"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="the scrape folder (entries.csv, entry_districts_2011.csv)")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--limit", type=int, help="code at most this many more entries (for a test)")
    ap.add_argument("--retry-llm", action="store_true", help="send again the entries whose LLM call failed")
    ap.add_argument("--no-relevance", action="store_true", help="skip the incident filter's LLM calls")
    ap.add_argument("--workers", type=int, default=4, help="incident filter calls at a time")
    a = ap.parse_args()
    folder = a.folder.expanduser()
    cache_path = folder / "coded.jsonl"

    raw = pd.read_csv(folder / "entries.csv", keep_default_na=False)
    raw["text"] = raw.text.str.strip()
    short = raw.text.str.len() < 20  # the server needs 20 characters or more
    entries = dict(zip(raw.entry_id[~short], raw.text[~short]))

    cache = load_cache(cache_path)
    todo = [i for i in entries if i not in cache]
    if a.retry_llm:
        todo += [i for i, c in cache.items() if c["deaths"]["llm_status"] in LLM_FAILED]
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f"{len(entries)} entries with text ({short.sum()} too short), {len(cache)} cached, coding {len(todo)}")
    if todo:
        code(entries, cache_path, a.server, todo)
        cache = load_cache(cache_path)

    rel_path = folder / f"relevance_v{PROMPT_VERSION}.jsonl"
    relevance = {r["entry_id"]: r for r in map(json.loads, rel_path.read_text().splitlines())} if rel_path.exists() else {}
    todo = [i for i in entries if i not in relevance]
    if todo and not a.no_relevance and os.environ.get("HF_TOKEN"):
        print(f"incident filter: {len(relevance)} cached, asking Llama about {len(todo)}")
        judge_relevance(entries, rel_path, todo, a.workers)
        relevance = {r["entry_id"]: r for r in map(json.loads, rel_path.read_text().splitlines())}

    places = pd.read_csv(folder / "entry_districts_2011.csv", dtype={"pc11_district_id": "Int64"})
    places = places[places.placed == "one district"]
    states = (pd.read_csv(CROSSWALK, dtype={"pc11_state_id": "Int64", "pc11_district_id": "Int64"})
              [["pc11_state_id", "pc11_district_id"]].drop_duplicates())
    assert not states.pc11_district_id.duplicated().any()
    places = places.merge(states, on="pc11_district_id", how="left", validate="many_to_one")
    assert places.pc11_state_id.notna().all()

    coded = pd.DataFrame([row(i, c) for i, c in cache.items()])
    llm = coded.entry_id.map(lambda i: relevance.get(i, {}).get("incident"))
    coded.insert(1, "incident", [int(x) if x is not None else a_ for x, a_ in zip(llm, coded.action_incident)])
    coded.insert(2, "incident_source", ["llm" if x is not None else "action_rule" for x in llm])
    coded.insert(3, "incident_kind", coded.entry_id.map(lambda i: relevance.get(i, {}).get("kind")))
    coded.insert(4, "action_incident", coded.pop("action_incident"))
    out = places[["entry_id", "date", "pc11_state_id", "pc11_district_id", "district_source", "review"]] \
        .rename(columns={"review": "district_review"}) \
        .merge(coded, on="entry_id", how="inner", validate="one_to_one")
    out.insert(2, "year", pd.to_datetime(out.date).dt.year)
    out = out.sort_values(["date", "entry_id"])
    missing = len(places) - len(out)
    out.to_csv(OUT, index=False)

    d = coded
    print(f"\nwrote {OUT.relative_to(REPO)}: {len(out)} placed entries ({missing} placed but not yet coded)")
    print(f"coded {len(d)}: low confidence {d.low_confidence.mean():.1%}; deaths estimated "
          f"{d.deaths_estimated.mean():.1%}; sent to the LLM {(d.llm_status != "not_needed").mean():.1%}; "
          f"deaths check {d.deaths_check.sum()}")
    failed = sum(c["deaths"]["llm_status"] in LLM_FAILED for c in cache.values())
    print(f"incident: {d.incident.mean():.1%} of coded entries ({(d.incident_source == 'llm').mean():.1%} "
          f"from Llama), {out.incident.mean():.1%} of placed ({(out.incident == 0).sum()} placed entries marked 0); "
          f"action rule alone {d.action_incident.mean():.1%}")
    if failed:
        print(f"LLM failed for {failed} entries (they keep Flan-T5's count); rerun with --retry-llm")


if __name__ == "__main__":
    main()
