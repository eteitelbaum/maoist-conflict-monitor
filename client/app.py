"""Maoist Conflict Monitor: Dash client.

Run from the repository root:   python client/app.py     (http://127.0.0.1:8050)
On a host:                      gunicorn --chdir client app:server

Four tabs:
- Map: a district map of the hand-coded incidents, 2005-2016, or of the model-coded SATP
  entries, 2017-2026 (only those with an action, a stopgap relevance filter). Filter changes recolor the
  districts without resending their shapes: the shapes load once from assets/, and a
  JavaScript style function (assets/map.js) colors them from the layer's `hideout`.
- Model performance: test-set scores of the served models next to the papers' models
  (models_tab.py, from data/model_views.json).
- Code a report: sends a report to the coding server (SERVER_URL) and shows its answer;
  the code is in coder.py, with a row showing which pipeline steps ran.
- About: data, models and scores (about_tab.py).
"""

import dash_leaflet as dl
from dash import Dash, Input, Output, State, callback, dcc, html, no_update

import coder  # noqa: F401 -- registers the "Code a report" callbacks
import about_tab
import models_tab  # the "Model Performance" tab
from mapdata import (EMPTY, INDIA_BOUNDS, PERPETRATORS, STATE_BOUNDS, STATE_IDS, STATE_NAMES, YEARS,
                     district_colors, filter_incidents, legend_labels)

COUNTS = {"Incidents": "incidents", "Deaths": "deaths"}
SCALES = {"Total": False, "Rate per 100,000 people per year": True}
SOURCES = {"Hand-coded, {}–{}".format(*YEARS["hand"]): "hand",
           "Model-coded, {}–{}".format(*YEARS["model"]): "model"}
FIRST_YEAR, LAST_YEAR = YEARS["hand"]  # the map opens on the hand-coded incidents
PLAY_MS = 1200  # time on each year when playing

app = Dash(__name__, title="Maoist Conflict Monitor", compress=True)
server = app.server  # for gunicorn

# --- Layout ------------------------------------------------------------------------------
def year_marks(first, last):
    return {y: f"’{y % 100:02d}" for y in range(first, last + 1)}


controls = html.Div(className="sidebar", children=[
    html.Label("Data", className="ctl"),
    dcc.RadioItems(id="source", options=list(SOURCES), value=list(SOURCES)[0]),

    html.Label("State", htmlFor="state", className="ctl"),
    dcc.Dropdown(id="state", options=["All States"] + sorted(STATE_IDS), value="All States",
                 clearable=False),

    html.Label("Years", className="ctl"),
    dcc.RangeSlider(id="years", min=FIRST_YEAR, max=LAST_YEAR, step=1, value=[FIRST_YEAR, LAST_YEAR],
                    marks=year_marks(FIRST_YEAR, LAST_YEAR),
                    allowCross=True),
    html.Button("▶ Play", id="play", className="play",
                title="Step through the years one at a time"),
    dcc.Interval(id="ticker", interval=PLAY_MS, disabled=True),

    html.Label("Action Taker", className="ctl"),
    dcc.RadioItems(id="perpetrator", options=list(PERPETRATORS), value="All"),

    html.Label("Color Districts By", className="ctl"),
    dcc.RadioItems(id="count", options=list(COUNTS), value="Incidents"),

    html.Label("Show As", className="ctl"),
    dcc.RadioItems(id="scale", options=list(SCALES), value="Total"),

    html.P(id="n-selected", className="note"),
])

district_layer = dl.GeoJSON(
    id="districts",
    url=app.get_asset_url("districts_2011.geojson"),  # loaded once by the browser
    style={"variable": "satp.districtStyle"},          # functions in assets/map.js
    hoverStyle={"variable": "satp.hoverStyle"},
    hideout={"colors": {}, "states": None},
)
state_layer = dl.GeoJSON(url=app.get_asset_url("states_2011.geojson"),
                         style={"variable": "satp.stateStyle"}, interactive=False)

the_map = html.Div(className="map-box", children=[
    dl.Map(id="map", bounds=INDIA_BOUNDS, zoomSnap=0.25, className="map",
           trackViewport=False,  # not needed; dash-leaflet 1.1.3 errors tracking a map started from bounds
           children=[
        dl.TileLayer(url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                         "World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                     attribution="Tiles © Esri, boundaries from SHRUG (2011 Census)", maxZoom=16),
        district_layer,
        state_layer,
    ]),
    html.Div(id="info", className="info"),  # hover panel, over the map's top-right corner
])

map_tab = html.Div(className="body", children=[
    controls,
    html.Main(children=[
        html.H2(id="map-title"),
        html.Div(id="legend", className="legend"),
        the_map,
        html.P(id="caption", className="note"),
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
@callback(Output("years", "min"), Output("years", "max"), Output("years", "marks"),
          Output("years", "value", allow_duplicate=True),
          Output("ticker", "disabled", allow_duplicate=True),
          Output("play", "children", allow_duplicate=True),
          Input("source", "value"), prevent_initial_call=True)
def switch_source(label):
    """New year range for the chosen data, all years selected; stops the play button."""
    first, last = YEARS[SOURCES[label]]
    return first, last, year_marks(first, last), [first, last], True, "▶ Play"


@callback(
    Output("districts", "hideout"), Output("values", "data"), Output("legend", "children"),
    Output("map-title", "children"), Output("caption", "children"), Output("n-selected", "children"),
    Input("state", "value"), Input("years", "value"), Input("perpetrator", "value"),
    Input("count", "value"), Input("scale", "value"), Input("source", "value"),
)
def recolor(state, years, perp_label, count_label, scale_label, source_label):
    """New colors for the current filters: only these go to the browser, not the shapes."""
    years = sorted(years)
    count, per_year = COUNTS[count_label], SCALES[scale_label]
    perpetrator = PERPETRATORS[perp_label]
    source = SOURCES[source_label]
    first, last = YEARS[source]
    years = [min(max(y, first), last) for y in years]  # the slider may still hold the other range
    table, edges, colors = district_colors(state, years, perpetrator, count, per_year, source)

    states = None if state == "All States" else STATE_IDS[state]
    hideout = {"colors": table["color"].to_dict(), "states": states}
    values = table[["incidents", "deaths", "incidents_rate", "deaths_rate"]].to_dict("index")

    measure = f"{count_label} per 100,000 People per Year" if per_year else count_label
    decimals = 2 if per_year else 0
    boxes = [html.Span([html.I(style={"background": c}), t])
             for c, t in zip(colors, legend_labels(edges, decimals))]
    boxes.append(html.Span([html.I(style={"background": EMPTY}), f"No {count}"]))
    legend = [html.B(measure)] + boxes

    inc = filter_incidents(state, years, perpetrator, source)
    n_unmatched = int(inc["pc11_district_id"].isna().sum())
    n_deaths = int(inc["total_fatalities"].sum())
    period = f"{years[0]}–{years[1]}" if years[0] != years[1] else str(years[0])
    what = (f"{count} per 100,000 people (2011 Census) per year, averaged over {period}"
            if per_year else f"number of {count}, {period}")
    classes = ("pooled over every single year, so colors compare across years"
               if years[0] == years[1] else f"of the districts with at least one {count[:-1]}")
    if source == "hand":
        deaths_note = (" Deaths are as coded from SATP's reports. They count all sides, including "
                       "attackers claimed killed, but not injuries." if count == "deaths" else "")
        left_off = (f" {n_unmatched} of the {len(inc):,} selected incidents have no matched district "
                    "and are not on the map.")
    else:
        deaths_note = (" Deaths are counted only in armed assaults and bombings, on all sides but "
                       "not injuries." if count == "deaths" else "")
        left_off = (" Our models coded SATP's reports. Reports where they find no action are left off, "
                    "as are reports they could not place in one district. See the About tab.")
    caption = (f"Each district's color is its {what}. Colors are {max(len(edges) - 1, 0)} quantile "
               f"classes {classes}, and light grey means no {count}.{deaths_note}{left_off}")
    title = f"{measure} by District, {period}"
    return (hideout, values, legend, title, caption,
            f"{len(inc):,} incidents and {n_deaths:,} deaths selected")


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
