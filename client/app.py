"""Maoist Conflict Monitor: Dash client.

Run from the repository root:   python client/app.py     (http://127.0.0.1:8050)
On a host:                      gunicorn --chdir client app:server

For now one view: a district map of the hand-coded incidents, 2005-2016. Filter changes
recolor the districts without resending their shapes: the shapes load once from assets/,
and a JavaScript style function (assets/map.js) colors them from the layer's `hideout`.
"""

import dash_leaflet as dl
from dash import Dash, Input, Output, State, callback, dcc, html, no_update

from mapdata import (EMPTY, FIRST_YEAR, INDIA_BOUNDS, LAST_YEAR, PERPETRATORS, STATE_BOUNDS,
                     STATE_IDS, STATE_NAMES, district_colors, filter_incidents, legend_labels)

MEASURES = {"Incidents": False, "Incidents per 100,000 people per year": True}
PLAY_MS = 1200  # time on each year when playing

app = Dash(__name__, title="Maoist Conflict Monitor", compress=True)
server = app.server  # for gunicorn

# --- Layout ------------------------------------------------------------------------------
controls = html.Div(className="sidebar", children=[
    html.Label("State", htmlFor="state", className="ctl"),
    dcc.Dropdown(id="state", options=["All states"] + sorted(STATE_IDS), value="All states",
                 clearable=False),

    html.Label("Years", className="ctl"),
    dcc.RangeSlider(id="years", min=FIRST_YEAR, max=LAST_YEAR, step=1, value=[FIRST_YEAR, LAST_YEAR],
                    marks={y: f"’{y % 100:02d}" for y in range(FIRST_YEAR, LAST_YEAR + 1)},
                    allowCross=True),
    html.Button("▶ Play", id="play", className="play",
                title="Step through the years one at a time"),
    dcc.Interval(id="ticker", interval=PLAY_MS, disabled=True),

    html.Label("Action taker", className="ctl"),
    dcc.RadioItems(id="perpetrator", options=list(PERPETRATORS), value="All"),

    html.Label("Map shows", className="ctl"),
    dcc.RadioItems(id="measure", options=list(MEASURES), value="Incidents"),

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
                     attribution="Tiles © Esri; boundaries: SHRUG (2011 Census)", maxZoom=16),
        district_layer,
        state_layer,
    ]),
    html.Div(id="info", className="info"),  # hover panel, over the map's top-right corner
])

app.layout = html.Div(className="page", children=[
    html.H1(f"Maoist Violence in India, {FIRST_YEAR}–{LAST_YEAR}"),
    html.Div(className="body", children=[
        controls,
        html.Main(children=[
            html.H2(id="map-title"),
            html.Div(id="legend", className="legend"),
            the_map,
            html.P(id="caption", className="note"),
        ]),
    ]),
    dcc.Store(id="values"),  # each district's count and rate, for the hover panel
])


# --- Callbacks ---------------------------------------------------------------------------
@callback(
    Output("districts", "hideout"), Output("values", "data"), Output("legend", "children"),
    Output("map-title", "children"), Output("caption", "children"), Output("n-selected", "children"),
    Input("state", "value"), Input("years", "value"), Input("perpetrator", "value"),
    Input("measure", "value"),
)
def recolor(state, years, perp_label, measure):
    """New colors for the current filters: only these go to the browser, not the shapes."""
    years = sorted(years)
    per_year = MEASURES[measure]
    perpetrator = PERPETRATORS[perp_label]
    table, edges, colors = district_colors(state, years, perpetrator, per_year)

    states = None if state == "All states" else STATE_IDS[state]
    hideout = {"colors": table["color"].to_dict(), "states": states}
    values = table[["incidents", "rate"]].to_dict("index")

    decimals = 2 if per_year else 0
    boxes = [html.Span([html.I(style={"background": c}), t])
             for c, t in zip(colors, legend_labels(edges, decimals))]
    boxes.append(html.Span([html.I(style={"background": EMPTY}), "No incidents"]))
    legend = [html.B(measure)] + boxes

    inc = filter_incidents(state, years, perpetrator)
    n_unmatched = int(inc["pc11_district_id"].isna().sum())
    period = f"{years[0]}–{years[1]}" if years[0] != years[1] else str(years[0])
    what = (f"incidents per 100,000 people (2011 Census) per year, averaged over {period}"
            if per_year else f"number of incidents, {period}")
    classes = ("pooled over every single year, so colors compare across years"
               if years[0] == years[1] else "of the districts with at least one incident")
    caption = (f"Each district's color is its {what}. Colors are {max(len(edges) - 1, 0)} quantile "
               f"classes {classes}; light grey: no incidents. {n_unmatched} of the {len(inc):,} "
               "selected incidents have no matched district and are not on the map.")
    title = ("Incidents per 100,000 people per year, by district" if per_year
             else "Incidents by district") + f", {period}"
    return hideout, values, legend, title, caption, f"{len(inc):,} incidents selected"


@callback(Output("map", "viewport"), Input("state", "value"), prevent_initial_call=True)
def zoom_to_state(state):
    """Fly to the selected state, or back to all of India."""
    bounds = INDIA_BOUNDS if state == "All states" else STATE_BOUNDS[state]
    return {"bounds": bounds, "transition": "flyToBounds"}


@callback(Output("info", "children"), Input("districts", "hoverData"), Input("values", "data"),
          State("state", "value"))
def hover_panel(feature, values, state):
    """Name, state, count and rate of the district under the mouse."""
    if not feature or not values:
        return html.Span("Hover over a district", className="hint")
    p = feature["properties"]
    if state != "All states" and p["pc11_state_id"] not in STATE_IDS[state]:
        return html.Span("Outside the selected state", className="hint")
    v = values.get(p["pc11_district_id"], {"incidents": 0, "rate": None})
    # one shape has no population: the part of Jammu and Kashmir the 2011 Census did not cover
    rate = "n/a" if v["rate"] is None else f"{v['rate']:.2f}"
    population = "n/a" if p.get("population") is None else f"{int(p['population']):,}"
    return [html.B(p["district_name"]), html.Br(),
            STATE_NAMES.get(p["pc11_state_id"], ""), html.Br(),
            f"Incidents: {v['incidents']:,}", html.Br(),
            f"Per 100,000 people per year: {rate}", html.Br(),
            f"Population (2011): {population}"]


# --- Play button -------------------------------------------------------------------------
@callback(Output("ticker", "disabled"), Output("play", "children"),
          Output("years", "value", allow_duplicate=True),
          Input("play", "n_clicks"), State("ticker", "disabled"), State("years", "value"),
          prevent_initial_call=True)
def play_pause(_, stopped, years):
    """Start (from the first year, unless already stepping through single years) or pause."""
    if not stopped:
        return True, "▶ Play", no_update
    single = years[0] == years[1] and years[0] < LAST_YEAR
    return False, "⏸ Pause", no_update if single else [FIRST_YEAR, FIRST_YEAR]


@callback(Output("years", "value"), Output("ticker", "disabled", allow_duplicate=True),
          Output("play", "children", allow_duplicate=True),
          Input("ticker", "n_intervals"), State("years", "value"), prevent_initial_call=True)
def step_year(_, years):
    """One tick: the next year; stop after the last."""
    year = years[0] + 1
    if year >= LAST_YEAR:
        return [LAST_YEAR, LAST_YEAR], True, "▶ Play"
    return [year, year], no_update, no_update


if __name__ == "__main__":
    app.run(debug=True)
