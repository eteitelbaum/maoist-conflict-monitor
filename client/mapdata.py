"""Data and color logic for the district map. No Dash code here, so it can be tested alone.

The map reads two things built here:
  - DISTRICTS: one row per 2011 Census district (ID, name, state, population)
  - district_colors(): for the current filters, each district's value and color
The browser already has the district shapes (assets/districts_2011.geojson); the app sends
it only the colors, through the GeoJSON layer's `hideout`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
DATA = HERE / "data"

# --- Incidents --------------------------------------------------------------------------
# Two sources, joined in ALL (column `coded`) so the year slider alone decides what is shown:
#   "hand":  one row per hand-coded incident, 2005-2016, with its 2011 district ID (99 have none)
#   "model": one row per scraped SATP entry, 2017-2026, coded by the app's server and placed in
#            one 2011 district; only entries the incident filter calls incidents (incident == 1)
# IDs are text with leading zeros ("07"): read as numbers they would not match the shapes.
INCIDENTS = pd.read_csv(DATA / "satp_incidents.csv",
                        dtype={"pc11_state_id": str, "pc11_district_id": str})

# radio label -> value in the perpetrator column (None = everyone). "Unknown" is the third
# label the perpetrator classifier predicts; 7 incidents with other codes show only under All.
PERPETRATORS = {"All": None, "Maoists": "Maoist", "Security forces": "Security", "Unknown": "Unknown"}

# --- Districts --------------------------------------------------------------------------
_shapes = json.loads((ASSETS / "districts_2011.geojson").read_text())
DISTRICTS = pd.DataFrame([f["properties"] for f in _shapes["features"]])[
    ["pc11_state_id", "pc11_district_id", "district_name", "population"]]

# Mainland only: Lakshadweep (31) and the Andaman and Nicobar Islands (35) have no incidents.
ISLANDS = {"31", "35"}


def _bounds(features):
    """[[south, west], [north, east]] around the features, the order Leaflet wants.
    GeoJSON coordinates are [lon, lat], so they are swapped here."""
    lons, lats = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            lons.append(c[0])
            lats.append(c[1])
        else:
            for part in c:
                walk(part)

    for f in features:
        walk(f["geometry"]["coordinates"])
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


INDIA_BOUNDS = _bounds([f for f in _shapes["features"]
                        if f["properties"]["pc11_state_id"] not in ISLANDS])
# SATP state name -> its 2011 state ID: the ID most of its incidents carry. Telangana's carry
# Andhra Pradesh's, since Telangana was part of Andhra Pradesh in 2011. (7 incidents in four
# states are matched to a district across the state border; they count, but lie outside the view.)
STATE_IDS = (INCIDENTS.dropna(subset=["pc11_state_id"]).groupby("state")["pc11_state_id"]
             .agg(lambda s: [s.mode()[0]]).to_dict())
STATE_BOUNDS = {state: _bounds([f for f in _shapes["features"]
                                if f["properties"]["pc11_state_id"] in ids])
                for state, ids in STATE_IDS.items()}
del _shapes  # the shapes themselves stay in the browser
STATE_NAMES = {f["properties"]["pc11_state_id"]: f["properties"]["state_name"]
               for f in json.loads((ASSETS / "states_2011.geojson").read_text())["features"]}

# The model-coded entries, with the same columns the map uses. Their state is SATP's name for it,
# from the 2011 state ID (Telangana from its ten 2011 districts, all inside Andhra Pradesh's ID).
TELANGANA_DISTRICTS = {str(d) for d in range(532, 542)}  # Adilabad to Khammam
_name_by_id = {ids[0]: state for state, ids in STATE_IDS.items() if state != "Telangana"}
_model = pd.read_csv(DATA / "model_coded_2017_2026.csv", dtype={"pc11_state_id": str, "pc11_district_id": str})
_model["pc11_state_id"] = _model["pc11_state_id"].str.zfill(2)
_model["pc11_district_id"] = _model["pc11_district_id"].str.zfill(3)
_model["state"] = np.where(_model["pc11_district_id"].isin(TELANGANA_DISTRICTS), "Telangana",
                           _model["pc11_state_id"].map(lambda i: _name_by_id.get(i, STATE_NAMES.get(i))))
MODEL_ENTRIES = _model  # every placed entry, incident or not
SOURCES = {"hand": INCIDENTS, "model": _model[_model["incident"] == 1]}
YEARS = {k: (int(v["year"].min()), int(v["year"].max())) for k, v in SOURCES.items()}
assert YEARS["hand"][1] < YEARS["model"][0]  # the two never share a year
ALL = pd.concat([v.assign(coded=k) for k, v in SOURCES.items()], ignore_index=True)
FIRST_YEAR, LAST_YEAR = YEARS["hand"][0], YEARS["model"][1]

# --- Colors -----------------------------------------------------------------------------
# ColorBrewer OrRd, as in the midterm, by number of classes; grey = no incidents.
ORRD = {3: ["#fee8c8", "#fdbb84", "#e34a33"],
        4: ["#fef0d9", "#fdcc8a", "#fc8d59", "#d7301f"],
        5: ["#fef0d9", "#fdcc8a", "#fc8d59", "#e34a33", "#b30000"]}
EMPTY = "#eeeeee"


def filter_incidents(state, years, perpetrator):
    """Incidents in the state (or all), year range and perpetrator (None = everyone): hand-coded
    for years to 2016, model-coded from 2017 (column `coded`)."""
    out = ALL[ALL["year"].between(years[0], years[1])]
    if state != "All States":
        out = out[out["state"] == state]
    if perpetrator is not None:
        out = out[out["perpetrator"] == perpetrator]
    return out


def class_breaks(values, k=5, decimals=1):
    """Quantile class edges: k classes with about equal numbers of districts (the midterm's rule).
    Rounded for a readable legend, outer edges rounded outward so every value fits; repeated
    edges dropped; fewer than 3 classes falls back to 3 equal classes from 0 to the maximum."""
    v = pd.Series(values).dropna()
    scale = 10 ** decimals
    edges = np.round(v.quantile(np.linspace(0, 1, k + 1)).to_numpy(), decimals)
    edges[0] = np.floor(v.min() * scale) / scale
    edges[-1] = np.ceil(v.max() * scale) / scale
    edges = sorted(set(edges.tolist()))
    if len(edges) < 4:
        top = edges[-1]
        edges = [0, round(top / 3, decimals + 1), round(2 * top / 3, decimals + 1), top]
    return edges


def _values(inc, n_years, count, per_year):
    """Each district's incidents and deaths, both as rates (per 100,000 people per year), and
    the value mapped: `count` is "incidents" or "deaths", as a total or a rate."""
    by_district = inc.groupby("pc11_district_id")
    out = DISTRICTS.set_index("pc11_district_id")[["population"]].copy()
    out["incidents"] = by_district.size().reindex(out.index, fill_value=0).astype(int)
    # deaths: all sides, as coded (total_fatalities); 2 incidents with no count add 0
    out["deaths"] = by_district["total_fatalities"].sum().reindex(out.index, fill_value=0).astype(int)
    for c in ("incidents", "deaths"):
        # per year, so the rate doesn't grow with the number of years selected
        out[f"{c}_rate"] = (out[c] / out["population"] / n_years * 100_000).round(2)
    column = f"{count}_rate" if per_year else count
    out["value"] = out[column].where(out[count] > 0)  # none: grey, not the lowest color
    return out


def district_colors(state, years, perpetrator, count, per_year):
    """Everything the map needs for one set of filters.

    Returns (table, edges, colors): table has one row per district (counts, rates, color);
    edges and colors are the legend's classes. Edges come from the districts with at least one
    incident (or death). For a single year (as when the play button steps through the years)
    they come from every single year from 2005 to 2026 pooled, each from its own data (hand-coded
    to 2016, model-coded from 2017), so a color means the same number in every year.
    """
    n_years = years[1] - years[0] + 1
    table = _values(filter_incidents(state, years, perpetrator), n_years, count, per_year)
    decimals = 2 if per_year else 0

    if n_years == 1:
        pooled = pd.concat([_values(filter_incidents(state, (y, y), perpetrator), 1, count, per_year)["value"]
                            for y in range(FIRST_YEAR, LAST_YEAR + 1)])
    else:
        pooled = table["value"]
    if pooled.dropna().empty:
        table["color"] = EMPTY
        return table, [], []

    edges = class_breaks(pooled, decimals=decimals)
    colors = ORRD[len(edges) - 1]
    # a class includes its lower edge; the top class also includes the maximum
    k = np.clip(np.searchsorted(edges, table["value"], side="right") - 1, 0, len(colors) - 1)
    table["color"] = np.where(table["value"].notna(), np.array(colors)[k], EMPTY)
    return table, edges, colors


def legend_labels(edges, decimals):
    """'1–3', '4–9', ...: for whole-number counts a class ends one below the next one's start."""
    def fmt(x):
        return f"{x:,.{decimals}f}"

    labels = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if decimals == 0 and i < len(edges) - 2:
            hi = hi - 1
        labels.append(fmt(lo) if lo == hi else f"{fmt(lo)}–{fmt(hi)}")
    return labels
