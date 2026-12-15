"""Test the incident filters on 2006-2016 SATP entries, where the coders' choice is known.

Each SATP entry in the months cached for location labeling (satp-geocoding) is compared with the
coded summaries dated within 3 days of it, by word overlap (the share of a summary's content words
found in the entry, as in location-labeling/link_satp.py). An entry is "coded" when some summary
reaches 0.6 and "uncoded" when none reaches 0.3; the band in between is left out. A sample of each
goes through both filters:

  llm      Llama-3.3-70B with the codebook's definition (llm_relevance.py)
  action   the stopgap rule: the action model finds at least one action (the server's /classify)

"Uncoded" is a noisy label: some of these entries are incidents the coders missed (satp-data #6).

    python server/check_relevance.py --geocoding ~/Documents/gw-code-satp/satp-geocoding \
        --out ~/Documents/gw-code-satp/data/satp-relevance-test [--n 300] [--server http://localhost:8000]

Needs HF_TOKEN and the server running. SATP text and the answers are cached in --out, outside the
repository; only counts are printed.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from llm_relevance import PROMPT_VERSION, LLMRelevance

STOP = set("""
a an and are as at be been but by for from had has have he her his in into is it its
of on or that the their them they this to was were which who with will would after
also over under near said district police reports area village station limits
""".split())  # link_satp.py's list
WINDOW = 3


def words(text):
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) > 2 and w not in STOP}


def best_overlap(entries, clean):
    """For each entry, the highest overlap with a coded summary dated within WINDOW days."""
    clean = clean.assign(words=clean.incident_summary.map(words))
    clean = clean[clean.words.str.len() > 0]
    by_day = {d: list(g.words) for d, g in clean.groupby("date")}
    out = []
    for date, text in zip(entries.date, entries.text):
        ew, best = words(text), 0.0
        for k in range(-WINDOW, WINDOW + 1):
            for sw in by_day.get(date + pd.Timedelta(days=k), []):
                best = max(best, len(sw & ew) / len(sw))
        out.append(best)
    return out


def load_cache(path):
    return {r["key"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geocoding", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300, help="entries per group")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    geo, out = a.geocoding.expanduser(), a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    sample_path = out / "sample.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, keep_default_na=False)
    else:
        entries = (pd.read_csv(geo / "location-labeling" / "data" / "satp_entries.csv", keep_default_na=False)
                   .drop_duplicates(["month", "entry_id"]))
        entries["date"] = pd.to_datetime(entries.date, errors="coerce")
        entries = entries[entries.date.dt.year.between(2006, 2016) & (entries.text.str.strip().str.len() >= 20)]
        clean = pd.read_csv(geo / "data" / "satp_clean.csv", usecols=["date", "incident_summary"])
        clean["date"] = pd.to_datetime(clean.date, errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
        entries["overlap"] = best_overlap(entries, clean)
        entries["group"] = pd.cut(entries.overlap, [-1, 0.3, 0.6, 2], right=False,
                                  labels=["uncoded", "between", "coded"])
        print(entries.group.value_counts().to_string())
        sample = pd.concat([entries[entries.group == g].sample(a.n, random_state=6401)
                            for g in ("coded", "uncoded")])
        sample["key"] = sample.month + "/" + sample.entry_id
        sample = sample[["key", "month", "entry_id", "date", "group", "overlap", "text"]]
        sample.to_csv(sample_path, index=False)

    # --- Llama ---
    llm_path = out / f"llm_v{PROMPT_VERSION}.jsonl"  # answers kept per prompt version
    cache = load_cache(llm_path)
    todo = [(k, t) for k, t in zip(sample.key, sample.text) if k not in cache]
    if todo:
        judge = LLMRelevance()

        def one(kt):
            k, t = kt
            try:
                inc, kind, raw = judge.judge(t)
            except Exception as e:  # noqa: BLE001
                return {"key": k, "incident": None, "kind": None, "raw": None, "error": type(e).__name__}
            return {"key": k, "incident": inc, "kind": kind, "raw": raw}

        with llm_path.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
            for i, r in enumerate(pool.map(one, todo), 1):
                if r.get("error") is None:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                if i % 100 == 0:
                    print(f"llm {i} of {len(todo)}", flush=True)
        cache = load_cache(llm_path)

    # --- action model, through the server ---
    act_path = out / "action.jsonl"
    act = load_cache(act_path)
    todo = [(k, t) for k, t in zip(sample.key, sample.text) if k not in act]
    with act_path.open("a") as f:
        for s in range(0, len(todo), 50):
            chunk = todo[s:s + 50]
            r = requests.post(f"{a.server}/classify", json={"reports": [t[:10000] for _, t in chunk]}, timeout=900)
            r.raise_for_status()
            for (k, _), c in zip(chunk, r.json()["results"]):
                f.write(json.dumps({"key": k, "labels": c["action_type"]["labels"]}) + "\n")
    act = load_cache(act_path)

    s = sample.copy()
    s["llm"] = s.key.map(lambda k: cache.get(k, {}).get("incident"))
    s["kind"] = s.key.map(lambda k: cache.get(k, {}).get("kind"))
    s["action"] = s.key.map(lambda k: bool(act[k]["labels"]))
    missing = s.llm.isna().sum()
    s = s[s.llm.notna()]
    s["llm"] = s.llm.astype(bool)
    print(f"\n{len(s)} entries ({missing} without an LLM answer)\n")
    print("Share called an incident, by group")
    print(s.groupby("group")[["llm", "action"]].mean().round(3).to_string())
    print("\nBoth filters, by group (llm / action)")
    print(pd.crosstab([s.group, s.llm], s.action).to_string())
    print("\nLLM kinds, by group")
    print(pd.crosstab(s.kind, s.group).to_string())
    s.drop(columns="text").to_csv(out / f"results_v{PROMPT_VERSION}.csv", index=False)


if __name__ == "__main__":
    main()
