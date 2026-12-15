"""Data and color logic for the district map. No Dash code here, so it can be tested alone.

The map reads four things built here:
  - DISTRICTS: one row per 2011 Census district (ID, name, state, population)
  - district_colors(): for the current filters, each district's value and color
  - POINTS / filter_points(): incidents placed at a village or town, for the points layer
  - clusters(): DBSCAN clusters of those points, as outlines
The browser already has the district shapes (assets/districts_2011.geojson); the app sends
it only the colors, through the GeoJSON layer's `hideout`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, mapping
from sklearn.cluster import DBSCAN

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


# The action and target filters: one 0/1 column per label, with the same names in the hand-coded
# and model-coded tables. An incident can have several actions and up to two targets.
ACTIONS = {"armed_assault": "Armed assault", "arrest": "Arrest", "bombing": "Bombing",
           "infrastructure": "Infrastructure attack", "surrender": "Surrender", "seizure": "Seizure",
           "abduction": "Abduction"}
TARGETS = {"civilians": "Civilians", "maoist": "Maoists", "security": "Security forces",
           "government_officials": "Government officials", "government_infrastructure": "Government infrastructure",
           "private_property": "Private property", "mining_company": "Mining companies", "ngos": "NGOs",
           "non_maoist_armed_group": "Non-Maoist armed groups", "no_target": "No target (mostly surrenders)"}


def filter_incidents(state, years, perpetrator, action=None, target=None, rows=None):
    """Incidents in the state (or all), year range, perpetrator, action and target (None = no
    filter): hand-coded for years to 2016, model-coded from 2017 (column `coded`). `rows` filters
    another table with the same columns (the points) instead of ALL."""
    rows = ALL if rows is None else rows
    out = rows[rows["year"].between(years[0], years[1])]
    if state != "All States":
        out = out[out["state"] == state]
    if perpetrator is not None:
        out = out[out["perpetrator"] == perpetrator]
    if action is not None:
        out = out[out[action] == 1]
    if target is not None:
        out = out[out[target] == 1]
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


def district_colors(state, years, perpetrator, count, per_year, action=None, target=None):
    """Everything the map needs for one set of filters.

    Returns (table, edges, colors): table has one row per district (counts, rates, color);
    edges and colors are the legend's classes. Edges come from the districts with at least one
    incident (or death). For a single year (as when the play button steps through the years)
    they come from every single year from 2005 to 2026 pooled, each from its own data (hand-coded
    to 2016, model-coded from 2017), so a color means the same number in every year.
    """
    n_years = years[1] - years[0] + 1
    table = _values(filter_incidents(state, years, perpetrator, action, target), n_years, count, per_year)
    decimals = 2 if per_year else 0

    if n_years == 1:
        pooled = pd.concat([_values(filter_incidents(state, (y, y), perpetrator, action, target), 1, count,
                                    per_year)["value"]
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


# --- Points -----------------------------------------------------------------------------
# Incidents placed at a village or town by satp-geocoding's location pipeline
# (batch/geocode_entries.py): the places a report names, matched to 2011 Census villages and
# towns (SHRUG) in its district. Only sure matches are shown: not a loose fallback match, and a
# spelling score (Jaro-Winkler and Levenshtein, averaged) of at least 0.9 when the names differ.
# On 100 hand-checked incidents, that rule kept 64 of the 84 placed, 89% of them at the right place.
# Places a report gives only as a subdistrict or a large area (a forest, a park) are left out too:
# their point is the area's center, which would look more precise than the report is.
POINT_FILES = {"hand": ("hand_coded_points_2005_2016.csv", "incident_number"),
               "model": ("model_coded_points_2017_2026.csv", "entry_id")}
ACTOR_COLORS = {"Maoist": "#e24d8b", "Security": "#1757ac", "Unknown": "#9887ef"}  # checked for color blindness
OTHER_COLOR = "#777777"  # the 7 incidents with other actor codes
ACTOR_NAMES = {"Maoist": "Maoists", "Security": "Security forces", "Unknown": "Unknown"}
RELATIONS = {"in": "In", "near": "Near", "limits": "Police station limits of"}


def _incident_key(x):
    """Hand-coded incident numbers are stored as decimals ("101010701.0")."""
    return str(int(float(x))) if pd.notna(x) else None


# one name per action and target, for hand-coded names and the models' labels alike
LABEL_NAMES = {
    "armed assault": "Armed assault", "arrest": "Arrest", "bombing": "Bombing",
    "facility/infrastructure attack": "Infrastructure attack", "infrastructure": "Infrastructure attack",
    "hijacking/kidnapping": "Abduction", "abduction": "Abduction",
    "seizure of money, weapons, property etc": "Seizure", "seizure": "Seizure", "surrender": "Surrender",
    "civilians": "Civilians", "government infrastructure": "Government infrastructure",
    "government officials": "Government officials", "government property": "Government property",
    "maoist": "Maoists", "mining company": "Mining company", "ngos": "NGOs",
    "non-maoist armed group": "Non-Maoist armed group", "non maoist armed group": "Non-Maoist armed group",
    "private property": "Private property", "security": "Security forces", "unknown": "Unknown",
}


def _labels(row, hand_columns, model_column):
    """Coded labels as text: the hand-coded first, second (third) columns, or the model's
    "a|b" label list, without "No Target"."""
    if row["coded"] == "hand":
        names = [row[c] for c in hand_columns if isinstance(row.get(c), str)]
    else:
        v = row[model_column]
        names = v.split("|") if isinstance(v, str) else []
    keys = [n.lower().replace("_", " ") for n in names if n]
    return ", ".join(LABEL_NAMES.get(k, k.capitalize()) for k in keys if k != "no target")


DEATH_SIDES = {"security_fatalities": "security forces", "maoist_fatalities": "Maoists",
               "civilian_fatalities": "civilians", "govt_official_fatalities": "officials",
               "other_armed_grp_fatalities": "other armed groups"}


def _deaths(row):
    """Deaths as coded. The model counts them only in armed assaults and bombings."""
    if row["coded"] == "model" and not (row["armed_assault"] or row["bombing"]):
        return "Not counted for this action"
    if pd.isna(row["total_fatalities"]):
        return "Unknown"
    text = f"{int(row['total_fatalities']):,}"
    if row["coded"] == "hand" and row["total_fatalities"] > 0:  # the hand-coded split by side
        sides = [(int(row[c]), name) for c, name in DEATH_SIDES.items() if pd.notna(row[c]) and row[c] > 0]
        if sides:
            text += " (" + ", ".join(f"{n:,} {name}" for n, name in sides) + ")"
    return text


def _load_points():
    parts = []
    for coded, (name, key) in POINT_FILES.items():
        if not (DATA / name).exists():
            continue
        pts = pd.read_csv(DATA / name, dtype={key: str})
        pts = pts[pts["confident"] & pts["lat"].notna() & pts["relation"].isin(list(RELATIONS))]
        inc = SOURCES[coded].assign(coded=coded)
        inc = inc.assign(key=inc[key].map(_incident_key) if coded == "hand" else inc[key])
        parts.append(pts.rename(columns={key: "key"}).merge(inc, on="key"))
    if not parts:
        return pd.DataFrame(columns=["lat", "lon", "year", "state", "perpetrator", "coded"])
    out = pd.concat(parts, ignore_index=True)
    out["action"] = out.apply(_labels, axis=1, args=(["first_action", "second_action", "third_action"],
                                                     "action_type_labels"))
    out["target"] = out.apply(_labels, axis=1, args=(["first_target", "second_target"], "target_type_labels"))
    out["deaths_text"] = out.apply(_deaths, axis=1)
    out["date"] = pd.to_datetime(out["date"], utc=True, format="ISO8601").dt.strftime("%-d %b %Y")
    return out


POINTS = _load_points()
# how many incidents could have a point at all (those with a district), for the caption
PLACEABLE = ALL.dropna(subset=["pc11_district_id"])


def filter_points(state, years, perpetrator, action=None, target=None):
    return filter_incidents(state, years, perpetrator, action, target, rows=POINTS)


def points_geojson(pts):
    """One circle per incident, colored by actor: the place on hover, the coded event on click."""
    def where(r):
        return f"{RELATIONS.get(r.relation, r.relation.capitalize())} {r.place}"

    def popup(r):
        rows = [("Date", r.date), ("Actor", ACTOR_NAMES.get(r.perpetrator, r.perpetrator)),
                ("Action", r.action or "None coded"), ("Target", r.target or "None coded"),
                ("Deaths", r.deaths_text),
                ("Coded by", "Hand" if r.coded == "hand" else "Our models")]
        cells = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        return f"<b>{where(r)}</b><table class='event'>{cells}</table>"

    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},  # GeoJSON is [lon, lat]
         "properties": {"color": ACTOR_COLORS.get(r.perpetrator, OTHER_COLOR),
                        "tooltip": where(r), "popup": popup(r)}}
        for r in pts.itertuples()]}


# --- DBSCAN clusters ---------------------------------------------------------------------
# As in the Week 10 map: haversine distance, so eps is an angle (km / Earth's radius), and a
# cluster needs MIN_SAMPLES incidents (incidents at the same village count separately).
EARTH_KM = 6371.0
MIN_SAMPLES = 5
KM_PER_DEG_LAT = 110.57


def clusters(pts, eps_km):
    """DBSCAN clusters of the points, as GeoJSON outlines: each cluster's convex hull plus 2 km.
    Returns (geojson, number of clusters, number of points in none)."""
    if len(pts) < MIN_SAMPLES:
        return {"type": "FeatureCollection", "features": []}, 0, len(pts)
    latlon = np.radians(pts[["lat", "lon"]].to_numpy())  # haversine wants [lat, lon] in radians
    labels = DBSCAN(eps=eps_km / EARTH_KM, min_samples=MIN_SAMPLES, metric="haversine",
                    algorithm="ball_tree").fit_predict(latlon)
    features = []
    for k in range(labels.max() + 1):
        member = pts[labels == k]
        # buffer in km: a flat projection around the cluster's center is close enough at this size
        lat0, lon0 = member["lat"].mean(), member["lon"].mean()
        km_per_deg_lon = KM_PER_DEG_LAT * np.cos(np.radians(lat0))
        xy = np.column_stack([(member["lon"] - lon0) * km_per_deg_lon, (member["lat"] - lat0) * KM_PER_DEG_LAT])
        hull = MultiPoint(xy).convex_hull.buffer(2, quad_segs=8)
        ring = np.asarray(hull.exterior.coords)
        coords = np.column_stack([ring[:, 0] / km_per_deg_lon + lon0, ring[:, 1] / KM_PER_DEG_LAT + lat0])
        features.append({"type": "Feature", "geometry": mapping(type(hull)([tuple(c) for c in coords])),
                         "properties": {"tooltip": f"{len(member):,} incidents in this cluster"}})
    return ({"type": "FeatureCollection", "features": features}, int(labels.max() + 1),
            int((labels == -1).sum()))
