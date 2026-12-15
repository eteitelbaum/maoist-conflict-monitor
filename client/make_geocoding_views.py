"""Build client/data/geocoding_views.json: how well incidents are placed at villages and towns
(the Geocoding view of the Model Performance tab).

Three views, totals only (no text, no rows):
  coverage    incidents with a 2011 district, by how the map places them (in, near, police station
              limits), for the hand-coded and model-coded years; the rest are not on the map
  agreement   2005-2016 incidents whose coders recorded a village: how often the place we picked has
              the same name, for the places on the map by relation, and for those left off
  validation  satp-geocoding's 100 hand-located incidents: how often each method places an incident
              within 1, 5 and 25 km of the hand-located point (preliminary: the rules were tuned on them)

Reads files outside the repository:
    python client/make_geocoding_views.py --geocoding ~/Documents/gw-code-satp/satp-geocoding

    <geocoding>/data/satp_location_matched_lat_long.csv              the coders' village names
    <geocoding>/location-labeling/data/evaluation_validation.csv     location-labeling/evaluate.py's results
and, in this repository, the points files in client/data/ (batch/geocode_entries.py), read the way
the map reads them (mapdata.py).
"""

import argparse
import difflib
import json
import re
from pathlib import Path

import pandas as pd

import mapdata

HERE = Path(__file__).resolve().parent
ALIKE = 0.85  # two words are the same name at this similarity (difflib ratio)
WITHIN = (1, 5, 25)  # km
METHODS = {  # evaluate.py's column -> name in the app
    "ours_km": "Our pipeline",
    "t5_km": "Flan-T5 with our matching",
    "india_pin_km": "Original dataset's coordinates",
    "mordecai_first_km": "Mordecai 3.5",
}


def words(name):
    return [w for w in re.split(r"[^a-z]+", str(name).lower()) if w]


def same_place(a, b):
    """The same name: spelled alike, or every word of one is in the other ("Chatro" and "Chatro Bazar")."""
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return False
    if difflib.SequenceMatcher(None, "".join(wa), "".join(wb)).ratio() >= ALIKE:
        return True
    short, long_ = sorted([wa, wb], key=len)
    return all(any(difflib.SequenceMatcher(None, x, y).ratio() >= ALIKE for y in long_) for x in short)


def coverage():
    """Incidents with a 2011 district, and how many the map shows, by relation."""
    total = mapdata.PLACEABLE.groupby("coded").size()
    shown = mapdata.POINTS.groupby(["coded", "relation"]).size()
    return {coded: {"n": int(total[coded]), **{rel: int(shown.get((coded, rel), 0)) for rel in mapdata.RELATIONS}}
            for coded in ("hand", "model")}


def agreement(geocoding):
    name, key = mapdata.POINT_FILES["hand"]
    pts = pd.read_csv(HERE / "data" / name)
    coders = pd.read_csv(geocoding / "data" / "satp_location_matched_lat_long.csv",
                         usecols=["incident_number", "village_name"])
    both = pts.merge(coders, on=key).dropna(subset=["place", "village_name"])
    both = both[both["village_name"].astype(str).str.strip() != ""]
    both["agree"] = [same_place(a, b) for a, b in zip(both["place"], both["village_name"])]
    on_map = both["confident"] & both["lat"].notna() & both["relation"].isin(list(mapdata.RELATIONS))
    groups = [{"key": rel, "n": int((on_map & (both.relation == rel)).sum()),
               "agree": int(both.agree[on_map & (both.relation == rel)].sum())} for rel in mapdata.RELATIONS]
    groups.append({"key": "off_map", "n": int((~on_map).sum()), "agree": int(both.agree[~on_map].sum())})
    return {"n": len(both), "on_map": {"n": int(on_map.sum()), "agree": int(both.agree[on_map].sum())},
            "groups": groups}


def validation(geocoding):
    r = pd.read_csv(geocoding / "location-labeling" / "data" / "evaluation_validation.csv")
    pts = r[r["has_point"]]
    methods = []
    for col, label in METHODS.items():
        d = pts[col].dropna()
        methods.append({"key": col, "name": label, "with_point": len(d),
                        "within": {str(k): int((d <= k).sum()) for k in WITHIN},
                        "median_km": round(float(d.median()), 1)})
    return {"n": len(r), "placed": int((r["ours_pick"] != "none").sum()), "right": int(r["ours_place"].sum()),
            "with_point": len(pts), "methods": methods}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geocoding", type=Path, default=Path("~/Documents/gw-code-satp/satp-geocoding"))
    geocoding = ap.parse_args().geocoding.expanduser()

    views = {"coverage": coverage(), "agreement": agreement(geocoding), "validation": validation(geocoding)}
    print(json.dumps(views, indent=1))
    out = HERE / "data" / "geocoding_views.json"
    out.write_text(json.dumps(views, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
