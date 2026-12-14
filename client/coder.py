"""The "Code a Report" tab: send a report to the coding server and show what the models say.

The client holds no models. It POSTs the text to the server's /classify endpoint and draws
the answer: one bar chart of probabilities per classifier, and a tile for the death count.
The server's address comes from SERVER_URL (default: a server running on this machine).
"""

import json
import os
from pathlib import Path

import plotly.graph_objects as go
import requests
from dash import Input, Output, State, callback, dcc, html, no_update

SERVER_URL = os.environ.get("SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 120  # seconds; the first call after a server starts, or the Llama step, can be slow
EXAMPLES = json.loads((Path(__file__).parent / "data" / "examples.json").read_text())["examples"]

# Colors (dataviz palette): a label the model picks vs. one it does not
PICKED, NOT_PICKED = "#257de0", "#c2c2c2"
GRID, INK, INK_2 = "#e7e7e7", "#191919", "#666666"

# Used until /model-info answers; the same values the server reports
DEFAULT_RULES = {"perpetrator": 0.8, "action_type": 0.5, "target_type": 0.4}
NAMES = {"perpetrator": "Who Acted", "action_type": "What They Did", "target_type": "Whom It Targeted"}
LLM_NOTES = {
    "no_token": "the Llama step is off on this server",
    "daily_limit": "the server's daily limit of Llama calls is used up",
    "out_of_credit": "the server is out of inference credit",
    "error": "the Llama call failed",
}

_rules = {}  # thresholds from the server, fetched once

SPELLED = {"maoist": "Maoist", "non_maoist_armed_group": "Non-Maoist armed group"}


def pretty(label):
    """The server's label names (armed_assault) as words (Armed assault)."""
    return SPELLED.get(label.lower(), label.replace("_", " ").capitalize())


def rules():
    """Each classifier's threshold, from the server's /model-info (defaults until it answers)."""
    if not _rules:
        try:
            info = requests.get(f"{SERVER_URL}/model-info", timeout=10).json()
            got = {t: info[t]["threshold"] for t in ("action_type", "target_type")}
            got["perpetrator"] = DEFAULT_RULES["perpetrator"]  # its flag line, not a threshold
            got["llm_model"] = info["deaths"]["llm_step"]["model"] or "the LLM"
            _rules.update(got)
        except (requests.RequestException, KeyError, ValueError):
            return DEFAULT_RULES | {"llm_model": "the LLM"}
    return _rules


# --- Layout ------------------------------------------------------------------------------
def layout():
    return html.Div(className="coder", children=[
        html.Div(className="coder-input", children=[
            html.Label("Start From an Example", htmlFor="example", className="ctl"),
            dcc.Dropdown(id="example", clearable=False, value=0,
                         options=[{"label": e["label"], "value": i} for i, e in enumerate(EXAMPLES)]),
            html.Label("Report", htmlFor="report", className="ctl"),
            dcc.Textarea(id="report", value=EXAMPLES[0]["text"], className="report",
                         placeholder="Paste a report of an incident (20 to 10,000 characters)"),
            html.Button("Code It", id="code-it", className="code-it"),
            html.P(className="note", children=[
                "Examples are reports from the South Asia Terrorism Portal (",
                html.A("satp.org", href="https://www.satp.org", target="_blank"),
                "), all from held-out test sets the models never saw in training. "
                "Edit one, or paste your own."]),
        ]),
        dcc.Loading(type="dot", color=PICKED, parent_className="coding-wrap", children=html.Div(id="coding", className="coding",
                    children=html.P("Press “Code It” to code the report.", className="note"))),
    ])


# --- Pieces of the answer ----------------------------------------------------------------
def status(kind, text):
    """A status badge: icon and words, never color alone."""
    icon = {"good": "✓", "warning": "⚠", "critical": "✕"}[kind]
    return html.Div(className=f"badge {kind}", children=[html.Span(icon, className="icon"), text])


def prob_chart(task, result, cut):
    """Horizontal bars, one per label, highest on top. Blue: the model picks it."""
    probs = result["probabilities"]
    picked = {result["label"]} if task == "perpetrator" else set(result["labels"])
    close = set(result.get("close_calls", []))
    order = sorted(probs, key=probs.get)  # plotly draws the first bar at the bottom

    def tick(lab):
        return ("✓ " if lab in picked else "") + pretty(lab) + (" (close call)" if lab in close else "")

    def tip(lab):
        if task == "perpetrator":
            return "picked: the most likely" if lab in picked else "not picked"
        return f"{'passes' if probs[lab] >= cut else 'below'} the {cut:.2f} threshold"

    fig = go.Figure(go.Bar(
        x=[probs[lab] for lab in order], y=[tick(lab) for lab in order], orientation="h",
        marker=dict(color=[PICKED if lab in picked else NOT_PICKED for lab in order], cornerradius=4),
        width=0.6, text=[f"{probs[lab]:.2f}" for lab in order], textposition="outside",
        textfont=dict(color=INK, size=12), cliponaxis=False,
        customdata=[tip(lab) for lab in order],
        hovertemplate="%{y}: %{x:.2f}<br>%{customdata}<extra></extra>",
    ))
    line_name = f"flag below {cut:.2f}" if task == "perpetrator" else f"threshold {cut:.2f}"
    fig.add_vline(x=cut, line=dict(color=INK_2, width=1.5, dash="dash"),
                  annotation=dict(text=line_name, font=dict(color=INK_2, size=11)),
                  annotation_position="top")
    fig.update_layout(
        height=60 + 26 * len(order), margin=dict(l=0, r=36, t=26, b=24),
        plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=12),
        xaxis=dict(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor=GRID,
                   zeroline=True, zerolinecolor=NOT_PICKED, tickfont=dict(color=INK_2, size=11)),
        yaxis=dict(automargin=True, ticksuffix="  "),
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def classifier_panel(task, result, cut):
    if task == "perpetrator":
        flag = (status("warning", f"Low confidence: top probability under {cut:.2f}")
                if result["low_confidence"] else status("good", "Confident"))
    elif not result["labels"]:
        flag = status("warning", "Low confidence: no label passes the threshold")
    elif result["close_calls"]:
        flag = status("warning", "Low confidence: a close call (within 0.20 of the threshold)")
    else:
        flag = status("good", "Confident")
    return html.Section(className="panel", children=[
        html.H3(NAMES[task]), flag, prob_chart(task, result, cut)])


def deaths_tile(d, llm_name):
    if not d["estimated"]:
        return html.Section(className="panel tile", children=[
            html.H3("Deaths"), html.Div("0", className="big"),
            html.P("Not counted: the models count deaths only when they find an armed assault "
                   "or a bombing, and found neither.", className="note")])
    t5 = f"Flan-T5 counted {d['t5_count']}"
    if d["llm_status"] == "not_needed":
        how = f"{t5}. Under 3, so no second count."
    elif d["llm_status"] == "answered":
        agree = "agree" if d["llm_count"] == d["t5_count"] else "disagree; Llama's count is used"
        how = f"{t5}; {llm_name} counted {d['llm_count']} (they {agree})."
    else:
        how = f"{t5}. A second count was due, but {LLM_NOTES[d['llm_status']]}."
    flag = (status("warning", "Check this count: the two models disagree or only one counted")
            if d["check"] else None)
    return html.Section(className="panel tile", children=[
        html.H3("Deaths"), html.Div(str(d["count"]), className="big"),
        html.P(how, className="note"), flag,
        html.P("All sides, including attackers claimed killed; injuries are not counted.",
               className="note")])


def compare_table(coding, coded):
    """The SATP-coded labels next to the model's, for a report from the test sets."""
    model = {"Who acted": pretty(coding["perpetrator"]["label"]),
             "What they did": ", ".join(map(pretty, coding["action_type"]["labels"])) or "none",
             "Whom it targeted": ", ".join(map(pretty, coding["target_type"]["labels"])) or "none",
             "Deaths": str(coding["deaths"]["count"])}
    hand = {"Who acted": pretty(coded["perpetrator"]), "What they did": pretty(coded["first_action"]),
            "Whom it targeted": pretty(coded["first_target"]), "Deaths": str(coded["deaths"])}
    head = html.Thead(html.Tr([html.Th(""), html.Th("Model"), html.Th("Hand-coded")]))
    body = html.Tbody([html.Tr([html.Td(k), html.Td(model[k]), html.Td(hand[k])]) for k in model])
    return html.Section(className="panel", children=[
        html.H3("Model vs. Hand-Coded"), html.Table([head, body], className="compare"),
        html.P("Hand-coded: the first action and target the coders recorded.", className="note")])


# --- Callbacks ---------------------------------------------------------------------------
@callback(Output("report", "value"), Input("example", "value"), prevent_initial_call=True)
def load_example(i):
    return EXAMPLES[i]["text"]


@callback(Output("coding", "children"), Input("code-it", "n_clicks"),
          State("report", "value"), State("example", "value"), prevent_initial_call=True)
def code_report(_, text, i):
    text = (text or "").strip()
    if not 20 <= len(text) <= 10_000:
        return status("warning", "A report must be 20 to 10,000 characters long.")
    try:
        r = requests.post(f"{SERVER_URL}/classify", json={"reports": [text]}, timeout=TIMEOUT)
    except requests.RequestException:
        return status("critical", f"The coding server at {SERVER_URL} is not answering. "
                                  "It may be starting up (about a minute); try again shortly.")
    if r.status_code != 200:
        return status("critical", f"The coding server returned an error ({r.status_code}).")
    coding = r.json()["results"][0]
    cut = rules()

    overall = (status("warning", "Low confidence: check the flags below before using this coding")
               if coding["low_confidence"] else status("good", "All three classifiers are confident"))
    panels = [classifier_panel(t, coding[t], cut[t])
              for t in ("perpetrator", "action_type", "target_type")]
    side = [deaths_tile(coding["deaths"], cut["llm_model"].split("/")[-1])]
    if text == EXAMPLES[i]["text"].strip():
        side.append(compare_table(coding, EXAMPLES[i]["coded"]))
    return [overall, html.Div(className="answer", children=[
        html.Div(panels, className="charts"), html.Div(side, className="side")])]
