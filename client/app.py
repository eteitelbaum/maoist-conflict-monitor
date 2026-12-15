"""Maoist Conflict Monitor: Dash client.

Run from the repository root:   python client/app.py     (http://127.0.0.1:8050)
On a host:                      gunicorn --chdir client app:server

Four tabs:
- Map: a district map of the hand-coded incidents, 2005-2016, and the model-coded SATP
  entries, 2017-2026 (only those the incident filter calls incidents). One year slider covers
  both, marked where the data change; the title names the data shown. Filters: state, years, actor,
  action and target. Filter changes recolor the districts without resending their shapes: the
  shapes come once with the page, and a JavaScript style function (assets/map.js) colors them
  from the layer's `hideout`. Two layers
  start off: incidents placed at a village or town (only sure matches), and DBSCAN clusters of them.
- Model performance: test-set scores of the served models next to the papers' models
  (models_tab.py, from data/model_views.json).
- Code a report: sends a report to the coding server (SERVER_URL) and shows its answer;
  the code is in coder.py, with a row showing which pipeline steps ran.
- About: data, models and scores (about_tab.py).
"""

import json
from pathlib import Path

import dash_leaflet as dl
from dash import Dash, Input, Output, State, callback, dcc, html, no_update

import coder  # noqa: F401 -- registers the "Code a report" callbacks
import about_tab
import models_tab  # the "Model Performance" tab
from mapdata import (ACTIONS, ACTOR_COLORS, ACTOR_NAMES, EMPTY, FIRST_YEAR, INDIA_BOUNDS, LAST_YEAR, PERPETRATORS,
                     STATE_BOUNDS, STATE_IDS, STATE_NAMES, TARGETS, YEARS, clusters, district_colors,
                     filter_incidents, filter_points, legend_labels, points_geojson)

COUNTS = {"Incidents": "incidents", "Deaths": "deaths"}
SCALES = {"Total": False, "Rate per 100,000 people per year": True}
SPLIT = YEARS["model"][0]  # first model-coded year
NO_FILTER = "all"  # the action and target dropdowns' "no filter" value
PLAY_MS = 1200  # time on each year when playing

app = Dash(__name__, title="Maoist Conflict Monitor", compress=True)
server = app.server  # for gunicorn

# --- Layout ------------------------------------------------------------------------------
def year_marks(first, last):
    """A tick for every year, a label for every other one (all 22 would crowd the slider)."""
    return {y: (f"’{y % 100:02d}" if (y - first) % 2 == 0 else "") for y in range(first, last + 1)}


controls = html.Div(className="sidebar", children=[
    html.Label("State", htmlFor="state", className="ctl"),
    dcc.Dropdown(id="state", options=["All States"] + sorted(STATE_IDS), value="All States",
                 clearable=False),

    html.Label("Years", className="ctl"),
    dcc.RangeSlider(id="years", min=FIRST_YEAR, max=LAST_YEAR, step=1, value=[FIRST_YEAR, LAST_YEAR],
                    marks=year_marks(FIRST_YEAR, LAST_YEAR), allowCross=True),
    # where the data change: the line sits halfway between '16 and '17 on the slider's track
    html.Div(className="coded-band", style={"--split": f"{(SPLIT - 0.5 - FIRST_YEAR) / (LAST_YEAR - FIRST_YEAR):.4f}"},
             children=[html.Span("Hand-coded", className="hand"), html.Span("Model-coded", className="model")]),
    html.Button("▶ Play", id="play", className="play",
                title="Step through the years one at a time"),
    dcc.Interval(id="ticker", interval=PLAY_MS, disabled=True),

    html.Label("Actor", className="ctl"),
    dcc.RadioItems(id="perpetrator", options=list(PERPETRATORS), value="All"),

    html.Label("Action", htmlFor="action", className="ctl"),
    dcc.Dropdown(id="action", options=[{"label": "All", "value": NO_FILTER}] + [{"label": v, "value": k}
                 for k, v in ACTIONS.items()], value=NO_FILTER, clearable=False),

    html.Label("Target", htmlFor="target", className="ctl"),
    dcc.Dropdown(id="target", options=[{"label": "All", "value": NO_FILTER}] + [{"label": v, "value": k}
                 for k, v in TARGETS.items()], value=NO_FILTER, clearable=False),

    html.Label("Color Districts By", className="ctl"),
    dcc.RadioItems(id="count", options=list(COUNTS), value="Incidents"),

    html.Label("Show As", className="ctl"),
    dcc.RadioItems(id="scale", options=list(SCALES), value="Total"),

    html.Label("Layers", className="ctl"),
    dcc.Checklist(id="layers", value=[], options=[
        {"label": "Show Points", "value": "points"},
        {"label": "Show Clusters (DBSCAN)", "value": "clusters"}]),
    html.Div(id="eps-box", hidden=True, children=[
        html.Label("Cluster Radius", className="ctl"),
        dcc.RadioItems(id="eps", options=[{"label": f"{k} km", "value": k} for k in (10, 25)], value=10,
                       inline=True),
    ]),

    html.P(id="n-selected", className="note"),
])

# The district shapes go in the page itself, not fetched by the browser after it loads: fetched,
# they could arrive after the first colors and stay blank until a hover redrew them.
DISTRICT_SHAPES = json.loads((Path(__file__).parent / "assets" / "districts_2011.geojson").read_text())
district_layer = dl.GeoJSON(
    id="districts",
    data=DISTRICT_SHAPES,
    style={"variable": "satp.districtStyle"},          # functions in assets/map.js
    hoverStyle={"variable": "satp.hoverStyle"},
    hideout={"colors": {}, "states": None},
)
state_layer = dl.GeoJSON(url=app.get_asset_url("states_2011.geojson"),
                         style={"variable": "satp.stateStyle"}, interactive=False)

EMPTY_LAYER = {"type": "FeatureCollection", "features": []}
the_map = html.Div(className="map-box", children=[
    dl.Map(id="map", bounds=INDIA_BOUNDS, zoomSnap=0.25, className="map",
           trackViewport=False,  # not needed; dash-leaflet 1.1.3 errors tracking a map started from bounds
           children=[
        dl.TileLayer(url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                         "World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                     attribution="Tiles © Esri, boundaries from SHRUG (2011 Census)", maxZoom=16),
        district_layer,
        state_layer,
        # points and cluster outlines in their own pane, above the districts: hovering a district
        # brings its shape to the front of the districts' pane, which would otherwise cover them
        dl.Pane(name="incidents", style={"zIndex": 450}, children=[
            dl.GeoJSON(id="points", data=EMPTY_LAYER, pointToLayer={"variable": "satp.pointMarker"}),
            # outlines over the points, unfilled so the points under them still respond to the mouse
            dl.GeoJSON(id="clusters", data=EMPTY_LAYER, style={"variable": "satp.clusterStyle"}),
        ]),
    ]),
    html.Div(id="info", className="info"),  # hover panel, over the map's top-right corner
])

map_tab = html.Div(className="body", children=[
    controls,
    html.Main(children=[
        html.H2(id="map-title"),
        html.Div(id="legend", className="legend"),
        the_map,
        html.Div(id="point-legend", className="legend points"),
        html.P(id="caption", className="note", children=(
            "Districts are shaded in quantile classes of the selected measure. Light grey denotes no incidents. "
            f"Years to {SPLIT - 1} are hand-coded and years from {SPLIT} are coded by our models. "
            "Deaths count all sides but not injuries. The optional points (preliminary) mark incidents "
            "placed at a village or town, and the clusters outline DBSCAN groups of those points. See the "
            "About tab for how incidents and deaths are counted, which ones are left off the map, and how "
            "points and clusters are made.")),
    ]),
])

app.layout = html.Div(className="page", children=[
    html.H1("Maoist Conflict Monitor"),
    dcc.Tabs(className="tabs", children=[
        dcc.Tab(label="Map of Incidents", children=map_tab),
        dcc.Tab(label="Model Performance", children=models_tab.layout()),
        dcc.Tab(label="Code a Report", children=coder.layout()),
        dcc.Tab(label="About", children=about_tab.layout()),
    ]),
    dcc.Store(id="values"),  # each district's counts and rates, for the hover panel
])


# --- Callbacks ---------------------------------------------------------------------------
@callback(
    Output("districts", "hideout"), Output("values", "data"), Output("legend", "children"),
    Output("map-title", "children"), Output("n-selected", "children"),
    Input("state", "value"), Input("years", "value"), Input("perpetrator", "value"),
    Input("action", "value"), Input("target", "value"), Input("count", "value"), Input("scale", "value"),
)
def recolor(state, years, perp_label, action, target, count_label, scale_label):
    """New colors for the current filters: only these go to the browser, not the shapes."""
    years = sorted(years)
    count, per_year = COUNTS[count_label], SCALES[scale_label]
    perpetrator = PERPETRATORS[perp_label]
    action, target = (None if v == NO_FILTER else v for v in (action, target))
    table, edges, colors = district_colors(state, years, perpetrator, count, per_year, action, target)
    hand, model = years[0] < SPLIT, years[1] >= SPLIT  # which data the years include

    states = None if state == "All States" else STATE_IDS[state]
    hideout = {"colors": table["color"].to_dict(), "states": states}
    values = table[["incidents", "deaths", "incidents_rate", "deaths_rate"]].to_dict("index")

    measure = f"{count_label} per 100,000 People per Year" if per_year else count_label
    decimals = 2 if per_year else 0
    boxes = [html.Span([html.I(style={"background": c}), t])
             for c, t in zip(colors, legend_labels(edges, decimals))]
    boxes.append(html.Span([html.I(style={"background": EMPTY}), f"No {count}"]))
    legend = [html.B(measure)] + boxes

    inc = filter_incidents(state, years, perpetrator, action, target)
    n_deaths = int(inc["total_fatalities"].sum())
    period = f"{years[0]}–{years[1]}" if years[0] != years[1] else str(years[0])
    coded = ("hand-coded" if not model else "model-coded" if not hand
             else f"hand-coded to {SPLIT - 1}, model-coded from {SPLIT}")
    title = f"{measure} by District, {period} ({coded})"
    return (hideout, values, legend, title,
            f"{len(inc):,} incidents and {n_deaths:,} deaths selected")


@callback(
    Output("points", "data"), Output("clusters", "data"), Output("point-legend", "children"),
    Output("eps-box", "hidden"),
    Input("state", "value"), Input("years", "value"), Input("perpetrator", "value"),
    Input("action", "value"), Input("target", "value"), Input("layers", "value"), Input("eps", "value"),
)
def points_layers(state, years, perp_label, action, target, layers, eps_km):
    """The two layers that start off: incidents placed at a point, and DBSCAN clusters of them."""
    show_points, show_clusters = "points" in layers, "clusters" in layers
    if not (show_points or show_clusters):
        return EMPTY_LAYER, EMPTY_LAYER, [], True
    years = sorted(years)
    perpetrator = PERPETRATORS[perp_label]
    action, target = (None if v == NO_FILTER else v for v in (action, target))
    pts = filter_points(state, years, perpetrator, action, target)

    legend = []
    if show_points:
        legend += [html.Span([html.I(className="dot", style={"background": c}), ACTOR_NAMES[a]])
                   for a, c in ACTOR_COLORS.items() if perpetrator in (None, a)]
    cluster_layer = EMPTY_LAYER
    if show_clusters:
        cluster_layer, _, _ = clusters(pts, eps_km)
        legend.append(html.Span([html.I(className="hull"), "DBSCAN cluster"]))
    return (points_geojson(pts) if show_points else EMPTY_LAYER, cluster_layer, legend,
            not show_clusters)


@callback(Output("map", "viewport"), Input("state", "value"), prevent_initial_call=True)
def zoom_to_state(state):
    """Fly to the selected state, or back to all of India."""
    bounds = INDIA_BOUNDS if state == "All States" else STATE_BOUNDS[state]
    return {"bounds": bounds, "transition": "flyToBounds"}


@callback(Output("info", "children"), Input("districts", "hoverData"), Input("values", "data"),
          State("state", "value"))
def hover_panel(feature, values, state):
    """Name, state, counts and rates of the district under the mouse."""
    if not feature or not values:
        return html.Span("Hover over a district", className="hint")
    p = feature["properties"]
    if state != "All States" and p["pc11_state_id"] not in STATE_IDS[state]:
        return html.Span("Outside the selected state", className="hint")
    v = values.get(p["pc11_district_id"])
    if v is None:
        return html.Span("No data for this district", className="hint")

    def rate(x):  # one shape has no population: the part of J&K the 2011 Census did not cover
        return "n/a" if x is None else f"{x:.2f}"

    population = "n/a" if p.get("population") is None else f"{int(p['population']):,}"
    return [html.B(p["district_name"]), html.Br(),
            STATE_NAMES.get(p["pc11_state_id"], ""),
            html.Table(className="nums", children=[
                html.Thead(html.Tr([html.Th(""), html.Th("Total"), html.Th("Per 100k/yr")])),
                html.Tbody([
                    html.Tr([html.Td("Incidents"), html.Td(f"{v['incidents']:,}"), html.Td(rate(v["incidents_rate"]))]),
                    html.Tr([html.Td("Deaths"), html.Td(f"{v['deaths']:,}"), html.Td(rate(v["deaths_rate"]))]),
                ]),
            ]),
            f"Population {population} (2011 Census)"]


# --- Play button -------------------------------------------------------------------------
@callback(Output("ticker", "disabled"), Output("play", "children"),
          Output("years", "value", allow_duplicate=True),
          Input("play", "n_clicks"), State("ticker", "disabled"), State("years", "value"),
          State("years", "min"), State("years", "max"), prevent_initial_call=True)
def play_pause(_, stopped, years, first, last):
    """Start (from the first year, unless already stepping through single years) or pause."""
    if not stopped:
        return True, "▶ Play", no_update
    single = years[0] == years[1] and years[0] < last
    return False, "⏸ Pause", no_update if single else [first, first]


@callback(Output("years", "value"), Output("ticker", "disabled", allow_duplicate=True),
          Output("play", "children", allow_duplicate=True),
          Input("ticker", "n_intervals"), State("years", "value"), State("years", "max"),
          prevent_initial_call=True)
def step_year(_, years, last):
    """One tick: the next year; stop after the last."""
    year = years[0] + 1
    if year >= last:
        return [last, last], True, "▶ Play"
    return [year, year], no_update, no_update


if __name__ == "__main__":
    app.run(debug=True)
