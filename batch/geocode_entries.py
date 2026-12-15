"""Place incidents at points with satp-geocoding's location pipeline: the model-coded 2017-2026
incidents, or with --hand the hand-coded 2005-2016 incidents.

The pipeline is satp-geocoding's location-labeling/suggest.py, used as it is (imported, not
changed): GPT-4o-mini lists the places a report names and says where the event happened; rules
match those places to SHRUG 2011 villages, towns and subdistricts in the report's 2011 district
(OpenStreetMap when SHRUG has nothing close) and resolve the pick. On satp-geocoding's 100
validation labels (2005-2016 incidents) it picked the labeled place for 79; preliminary, the
test labels are not done. For the model-coded years each report's SATP text stands in for the
coded summary, and the district is the one batch/match_districts.py placed it in. For the
hand-coded years (--hand) the input is the coded summary alone (from satp-geocoding's copy of
satp_clean.csv) and the coded 2011 district; the validation runs also had the linked SATP entry,
which exists only for the labeled sample. Incidents with no 2011 district (99) are skipped.

`confident` marks the picks the map shows: matched by name, not as a loose fallback (a closest
spelling offered when nothing in the district scores MATCH), with a spelling similarity of 0.9 or
more between the name in the text and the gazetteer's (picks with no spelling score, forest points
and some police-station limits, pass). On the 84 validation incidents the pipeline placed, this
keeps 64, and 89% of those are the labeled place (all 84: 81%). Chosen on those same labels, so
optimistic until the test labels are scored.

Run with satp-geocoding's environment (shapely, rapidfuzz, openai), OPENAI_API_KEY set:
    ~/Documents/gw-code-satp/satp-geocoding/.venv/bin/python batch/geocode_entries.py \\
        ~/Documents/gw-code-satp/data/satp-scrape [--limit 30] [--write]

Model answers are cached in <scrape>/geocode/ (outside both repositories), so a rerun only calls
for new reports. Without --write, results go to <scrape>/geocode/points[_hand].csv only; with
--write, also to client/data/model_coded_points_2017_2026.csv or hand_coded_points_2005_2016.csv
(coordinates, place names and match scores, no text).
"""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = {"model": REPO / "client" / "data" / "model_coded_points_2017_2026.csv",
       "hand": REPO / "client" / "data" / "hand_coded_points_2005_2016.csv"}
SURE_SPELLING = 0.9  # see `confident` above


def openai_key():
    """OPENAI_API_KEY from the environment, else from ~/.Renviron (never printed)."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    renviron = Path.home() / ".Renviron"
    if renviron.exists():
        for line in renviron.read_text().splitlines():
            m = re.match(r"\s*OPENAI_API_KEY\s*=\s*['\"]?([^'\"\s]+)", line)
            if m:
                os.environ["OPENAI_API_KEY"] = m.group(1)
                return
    sys.exit("OPENAI_API_KEY is not set")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="the scrape folder (entries.csv)")
    ap.add_argument("--geocoding", type=Path, default=Path("~/Documents/gw-code-satp/satp-geocoding"))
    ap.add_argument("--limit", type=int, help="a random sample of N incidents (for a test)")
    ap.add_argument("--write", action="store_true", help="also write the app's points file")
    ap.add_argument("--hand", action="store_true", help="the hand-coded 2005-2016 incidents instead")
    ap.add_argument("--workers", type=int, help="incidents run at once (default: suggest.WORKERS)")
    a = ap.parse_args()
    folder, geo = a.folder.expanduser(), a.geocoding.expanduser()

    sys.path.insert(0, str(geo / "location-labeling"))
    import suggest  # noqa: E402 -- satp-geocoding's pipeline
    suggest.CACHE = folder / "geocode"  # its cache and run log go here, not into satp-geocoding
    suggest.CACHE.mkdir(exist_ok=True)

    source = "hand" if a.hand else "model"
    key = "incident_number" if a.hand else "entry_id"
    if a.hand:
        def num(x):  # incident numbers are stored as decimals in the app's file ("101010701.0")
            return str(int(float(x))) if pd.notna(x) else None
        coded = pd.read_csv(REPO / "client" / "data" / "satp_incidents.csv", dtype=str)
        coded["incident_number"] = coded.incident_number.map(num)
        coded = coded.dropna(subset=["incident_number", "pc11_district_id"])  # 1 with no number, 99 with no district
        clean = pd.read_csv(geo / "data" / "satp_clean.csv", dtype=str, usecols=["incident_number", "incident_summary"])
        clean["incident_number"] = clean.incident_number.map(num)
        text = dict(clean.dropna(subset=["incident_number"])[["incident_number", "incident_summary"]].values)
    else:
        coded = pd.read_csv(REPO / "client" / "data" / "model_coded_2017_2026.csv",
                            dtype={"pc11_state_id": str, "pc11_district_id": str})
        coded = coded[coded.incident == 1]
        text = dict(pd.read_csv(folder / "entries.csv", keep_default_na=False)[["entry_id", "text"]].values)
    if a.limit:
        coded = coded.sample(a.limit, random_state=6401)
    shapes = json.loads((REPO / "client" / "assets" / "districts_2011.geojson").read_text())
    dname = {f["properties"]["pc11_district_id"]: f["properties"]["district_name"] for f in shapes["features"]}

    incidents = []
    for r in coded.itertuples():
        sid, did, rid = r.pc11_state_id.zfill(2), r.pc11_district_id.zfill(3), getattr(r, key)
        incidents.append({"incident_number": rid, "incident_summary": str(text[rid]).strip(),
                          "state_id": sid, "district_id_2011": did,
                          "district": dname.get(did, ""), "district_name_2011": dname.get(did, "")})

    openai_key()
    client = suggest.OpenAI()
    places = pd.read_parquet(suggest.DATA / "places.parquet")
    osm = pd.read_parquet(suggest.DATA / "osm_places.parquet")
    areas = suggest.Areas()
    suggest.load_descriptors(places, osm)
    for sid in {i["state_id"] for i in incidents}:
        areas.tree(sid)  # build before the workers share it
    ext_cache, where_cache = (suggest.read_jsonl(suggest.CACHE / f) for f in ("extractions.jsonl", "where.jsonl"))

    def work(inc):
        mentions = suggest.extract(client, ext_cache, inc, [])
        w = suggest.where(client, where_cache, inc, [])
        options, mentions, pick, reason = suggest.resolve(inc, mentions, w, places, osm, areas)
        o = options[pick - 1] if options and pick else {}
        lat = o.get("point_lat") if pd.notna(o.get("point_lat", float("nan"))) else o.get("lat")
        lon = o.get("point_lon") if pd.notna(o.get("point_lon", float("nan"))) else o.get("lon")
        match, spell = o.get("match"), o.get("spelling")
        spell = None if spell is None or pd.isna(spell) else round(float(spell), 3)
        confident = bool(o) and match != "loose" and (spell is None or spell >= SURE_SPELLING)
        return {key: inc["incident_number"], "relation": o.get("relation", "none") or "none",
                "place": o.get("name", ""), "match": match or "", "spelling": spell, "confident": confident,
                "source": o.get("source", ""), "shrid2": o.get("shrid2", ""),
                "subdistrict_id": o.get("subdistrict_id", ""), "lat": lat, "lon": lon,
                "where_place": w.get("place", ""), "where_relation": w.get("relation", ""), "reason": reason}

    rows, failed = [], []
    with ThreadPoolExecutor(a.workers or suggest.WORKERS) as pool:
        futures = {pool.submit(work, inc): inc["incident_number"] for inc in incidents}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                rows.append(f.result())
            except SystemExit:
                raise
            except Exception as e:  # noqa: BLE001 -- one report's failure doesn't end the run
                failed.append(futures[f])
                print(f"{futures[f]} failed: {type(e).__name__}: {e}", flush=True)
            if n % 250 == 0:
                print(f"{n} of {len(incidents)}", flush=True)

    pts = pd.DataFrame(rows)
    pts.to_csv(suggest.CACHE / ("points_hand.csv" if a.hand else "points.csv"), index=False)
    cost = suggest.USAGE["prompt_tokens"] * suggest.PRICE["prompt"] + suggest.USAGE["completion_tokens"] * suggest.PRICE["completion"]
    print(f"\n{len(pts)} incidents placed or not ({len(failed)} failed); {suggest.USAGE['calls']} model calls, "
          f"about ${cost:.2f}")
    print(pts.relation.str.split().str[0].value_counts().to_string())
    print(f"with a point: {pts.lat.notna().mean():.1%}; confident (shown on the map): "
          f"{(pts.confident & pts.lat.notna()).mean():.1%}")
    if a.write:
        keep = [key, "relation", "place", "match", "spelling", "confident", "source", "shrid2",
                "subdistrict_id", "lat", "lon"]
        pts[keep].sort_values(key).to_csv(OUT[source], index=False)
        print(f"wrote {OUT[source].relative_to(REPO)}")


if __name__ == "__main__":
    main()
