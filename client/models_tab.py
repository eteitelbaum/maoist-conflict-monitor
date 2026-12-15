"""The "Model Performance" tab: how the served models do on held-out test sets, and on new reports.

Every number comes from data/model_views.json, written by make_model_views.py from the saved
test-set predictions and the papers' result tables, and from data/new_report_views.json, written
by make_new_report_views.py from the 2017-2026 batch and the incident filter's check (totals only,
no report text).
"""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from coder import GRID, INK, INK_2, NOT_PICKED, PICKED, pretty

V = json.loads((Path(__file__).parent / "data" / "model_views.json").read_text())
CLS, DEATHS = V["classification"], V["deaths"]
NEW = json.loads((Path(__file__).parent / "data" / "new_report_views.json").read_text())
GEO = json.loads((Path(__file__).parent / "data" / "geocoding_views.json").read_text())

SERVED = PICKED            # the model this app runs
OTHER = "#9a9a9a"          # the papers' other models
SECOND = "#f47230"         # a second series (palette slot 2)
BLUES = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]  # sequential

TASKS = {"perpetrator": "Actor", "action_type": "Action", "target_type": "Target",
         "deaths": "Deaths", "relevance": "Incident Filter", "geocoding": "Geocoding"}
KIND_NAMES = {"statement": "Statement", "propaganda": "Propaganda or outreach", "policy": "Policy",
              "court": "Court", "protest": "Protest or strike call", "operation": "Operation with no result",
              "statistics": "Statistics", "follow_up": "Follow-up", "threat": "Threat",
              "civic_action": "State civic action", "other": "Other"}
F1_NAMES = {"micro_f1": "micro F1", "macro_f1": "macro F1", "weighted_f1": "weighted F1"}
DEATH_SCORES = {"mae": "Mean absolute error", "exact": "Exact match", "exact_6plus": "Exact match at 6+ deaths"}


def cap(text):
    return text[0].upper() + text[1:]


def score_options(task):
    if task in ("relevance", "geocoding"):
        return [], None
    if task == "deaths":
        return [{"label": v, "value": k} for k, v in DEATH_SCORES.items()], "mae"
    head = CLS[task]["headline"]
    other = "macro_f1"
    return [{"label": cap(F1_NAMES[head]), "value": head},
            {"label": "Macro F1 (each label counts equally)", "value": other}], head


# --- Layout ------------------------------------------------------------------------------
def layout():
    return html.Div(className="body", children=[
        html.Div(className="sidebar", children=[
            html.Label("Model", className="ctl"),
            dcc.RadioItems(id="mv-task", options=[{"label": v, "value": k} for k, v in TASKS.items()],
                           value="perpetrator"),
            html.Label("Score", className="ctl", id="mv-score-label"),
            dcc.RadioItems(id="mv-score"),
            html.P("Classifier and death scores are based on held-out test sets.", className="note"),
            html.P("Classification is done with fine-tuned ConfliBERT models. Death counts come from a fine-tuned " 
            "Flan-T5-Large model for smaller counts and Llama-3.3-70B for larger counts.", className="note"),
            html.P("GPT-4.1 mini is prompted with a few labeled examples (few-shot) and is not fine-tuned.",
                   className="note"),
            html.P("See the About tab for more details.", className="note"),
        ]),
        html.Main(id="mv-panels", className="mv-grid"),
    ])


# --- Chart helpers -----------------------------------------------------------------------
def styled(fig, height, **kw):
    kw = {"margin": dict(l=0, r=40, t=10, b=30)} | kw
    fig.update_layout(
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=12),
        hoverlabel=dict(bgcolor="white", font_color=INK), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=NOT_PICKED, tickfont=dict(color=INK_2, size=11))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=NOT_PICKED, tickfont=dict(color=INK_2, size=11), automargin=True)
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def page_note(text):
    """A note under a view's panels, full width."""
    return html.P(text, className="note", style={"gridColumn": "1 / -1"})


def panel(title, note, graph, wide=False):
    return html.Section(className="panel" + (" wide" if wide else ""), children=[
        html.H3(title), html.P(note, className="note"), graph])


def hbars(names, values, colors, fmt, hover, x_range=None):
    """Horizontal bars, first item on top."""
    fig = go.Figure(go.Bar(
        x=values[::-1], y=names[::-1], orientation="h", width=0.65,
        marker=dict(color=colors[::-1], cornerradius=4), text=[fmt(v) for v in values[::-1]],
        textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=11),
        customdata=hover[::-1], hovertemplate="%{customdata}<extra></extra>"))
    return fig, dict(xaxis=dict(range=x_range), yaxis=dict(ticksuffix="  "), bargap=0.25)


# --- Classifier panels -------------------------------------------------------------------
def compare_panel(task, score):
    t = CLS[task]
    rows = [(r["model"], r[score], "fine-tuned") for r in t["paper"]
            if r["fraction"] == 1 and r["model"] != "ConfliBERT"]
    rows += [("GPT-4.1 mini", r[score], "prompted, few-shot") for r in t["paper_llms"]]
    rows.append(("ConfliBERT", t["served"]["metrics"][score], "fine-tuned, the model this app runs"))
    rows.sort(key=lambda r: -r[1])
    names = [r[0] for r in rows]
    fig, kw = hbars(names, [r[1] for r in rows], [SERVED if "this app" in r[2] else OTHER for r in rows],
                    lambda v: f"{v:.3f}", [f"{r[0]}<br>{r[2]}<br>{F1_NAMES[score]} {r[1]:.3f}" for r in rows],
                    x_range=[0, 1.08])
    return panel("Compared With Other Models", f"{cap(F1_NAMES[score])} on the test set. Comparison of fine-tuned ConfliBERT with other fine-tuned encoders and "
                 "GPT-4.1 mini.",
                 styled(fig, 300, **kw))  # as tall as the learning curve beside it


def curve_panel(task, score):
    t = CLS[task]
    fig = go.Figure()
    models = sorted({r["model"] for r in t["paper"]}, key=lambda m: m == "ConfliBERT")  # ConfliBERT last, on top
    for m in models:
        pts = sorted((r for r in t["paper"] if r["model"] == m), key=lambda r: r["train_n"])
        main = m == "ConfliBERT"
        fig.add_trace(go.Scatter(
            x=[p["train_n"] for p in pts], y=[p[score] for p in pts], mode="lines+markers", name=m,
            line=dict(color=SERVED if main else NOT_PICKED, width=2.5 if main else 1.5),
            marker=dict(size=8 if main else 6, color=SERVED if main else NOT_PICKED, line=dict(color="white", width=2)),
            hovertemplate=f"{m}<br>%{{x:,}} training reports<br>{F1_NAMES[score]} %{{y:.3f}}<extra></extra>"))
    gpt = t["paper_llms"][0][score]
    fig.add_hline(y=gpt, line=dict(color=INK_2, width=1.5, dash="dash"),
                  annotation=dict(text="GPT-4.1 mini", font=dict(color=INK_2, size=11)),
                  annotation_position="bottom right")
    sizes = sorted({(r["train_n"], r["fraction"]) for r in t["paper"]})
    fig.update_xaxes(tickvals=[n for n, _ in sizes], ticktext=[f"{f:.0%}" for n, f in sizes])
    last = sizes[-1][0]
    end = [r for r in t["paper"] if r["model"] == "ConfliBERT" and r["train_n"] == last][0]
    fig.add_annotation(x=np.log10(last), y=end[score], text="ConfliBERT", showarrow=False, xanchor="left",
                       xshift=8, font=dict(color=INK, size=11))
    return panel("With Less Training Data", f"{cap(F1_NAMES[score])} for five encoders compared with "
                 "ConfliBERT at 3% to 100% of the training data. The dashed line "
                 "is GPT-4.1 mini few-shot.",
                 styled(fig, 300, showlegend=False,
                        xaxis=dict(type="log", title=dict(text="Share of all training data", font=dict(size=11, color=INK_2))),
                        yaxis=dict(range=[0, 1.02])))


def label_panel(task):
    t = CLS[task]
    labels = t["served"]["labels"]
    support = {r["label"]: r["support"] for r in t["served"]["per_label"]}
    models = t["f1_by_model"]["models"]
    z = np.array(t["f1_by_model"]["f1"]).T  # rows: labels, columns: models
    names = [f"{pretty(lab)} ({support[lab]})" for lab in labels]
    fig = go.Figure(go.Heatmap(
        z=z, x=[m.replace(" few-shot", "") for m in models], y=names, zmin=0.4, zmax=1, showscale=False, xgap=2, ygap=2,
        colorscale=[[i / 6, c] for i, c in enumerate(BLUES)],
        text=[[f"{v:.2f}" for v in row] for row in z], texttemplate="%{text}", textfont=dict(size=11),
        hovertemplate="%{y}<br>%{x}<br>F1 %{z:.2f}<extra></extra>"))
    fig.add_shape(type="rect", x0=-0.5, x1=0.5, y0=-0.5, y1=len(labels) - 0.5,
                  line=dict(color=INK, width=2))
    return panel("F1 Score by Label", "Each model's F1 for each label. Test reports with the label in "
                 "brackets. ConfliBERT is outlined.",
                 styled(fig, 90 + 34 * len(labels), xaxis=dict(side="bottom", tickangle=-40, showgrid=False),
                        yaxis=dict(autorange="reversed", showgrid=False, ticksuffix="  "),
                        margin=dict(l=0, r=10, t=10, b=10)))


def error_panel(task):
    s = CLS[task]["served"]
    labels = [pretty(lab) for lab in s["labels"]]
    if task == "perpetrator":
        z = np.array(s["confusion"])
        share = z / z.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            z=share, x=labels, y=labels, colorscale=[[i / 6, c] for i, c in enumerate(BLUES)], zmin=0, zmax=1,
            showscale=False, xgap=2, ygap=2, text=[[f"{n}<br>{p:.0%}" for n, p in zip(rn, rp)] for rn, rp in zip(z, share)],
            texttemplate="%{text}", textfont=dict(size=12),
            hovertemplate="Human label %{y}, model's prediction %{x}<br>%{text}<extra></extra>"))
        graph = styled(fig, 280, xaxis=dict(title=dict(text="Model's prediction", font=dict(size=11, color=INK_2)),
                                            side="top", showgrid=False),
                       yaxis=dict(title=dict(text="Human labels", font=dict(size=11, color=INK_2)),
                                  autorange="reversed", showgrid=False))
        return panel("Confusion Matrix", "Test reports by human label and model prediction. The diagonal represents "
                     "the share predicted correctly.", graph)
    rows = sorted(s["per_label"], key=lambda r: min(r["precision"], r["recall"]))[::-1]
    names = [pretty(r["label"]) for r in rows]
    fig = go.Figure()
    for r, y in zip(rows, names):
        fig.add_trace(go.Scatter(x=[r["precision"], r["recall"]], y=[y, y], mode="lines",
                                 line=dict(color=NOT_PICKED, width=2), hoverinfo="skip", showlegend=False))
    for key, name, color, more in [
            ("recall", "Recall", SECOND,
             lambda r: f"{r['fn']} of {r['support']} missed"),
            ("precision", "Precision", SERVED,
             lambda r: f"{r['fp']} of {r['tp'] + r['fp']} false alarms")]:
        fig.add_trace(go.Scatter(
            x=[r[key] for r in rows], y=names, mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(color="white", width=2)),
            customdata=[more(r) for r in rows],
            hovertemplate="%{y}<br>" + key + " %{x:.2f}, %{customdata}<extra></extra>"))
    lo = min(min(r["precision"], r["recall"]) for r in rows)
    graph = styled(fig, 90 + 34 * len(rows), xaxis=dict(range=[max(0, lo - 0.05), 1.01]),
                   yaxis=dict(autorange="reversed", ticksuffix="  ", showgrid=False),
                   legend=dict(orientation="h", y=-0.15, x=0, font=dict(size=11)),
                   margin=dict(l=0, r=10, t=10, b=60))
    return panel("Precision and Recall by Label", "Precision is the share of the model's labels that are "
                 "correct. Recall is the share of the human labels that the model also assigned.", graph)


def confidence_panel(task):
    """Share of reports at or below each confidence level: test set vs new 2017-2026 reports."""
    c = NEW["confidence"][task]
    fig = go.Figure()
    for key, name, color in [("test", "Test reports", SERVED), ("new", "New reports, 2017–2026", SECOND)]:
        d = c[key]
        fig.add_trace(go.Scatter(
            x=c["grid"], y=d["ecdf"], mode="lines", name=f"{name} ({d['n']:,})", line=dict(color=color, width=2),
            hovertemplate=f"{name}<br>%{{y:.1%}} at or below %{{x:.2f}}<extra></extra>"))
    fig.add_vline(x=c["cutoff"], line=dict(color=INK_2, width=1.5, dash="dash"),
                  annotation=dict(text="flag", font=dict(color=INK_2, size=11)), annotation_position="top")
    full = [x for x, a, b in zip(c["grid"], c["test"]["ecdf"], c["new"]["ecdf"]) if a >= 1 and b >= 1]
    x_range = [c["grid"][0], min(c["grid"][-1], (full[0] if full else c["grid"][-1]) + 0.03)]
    if task == "perpetrator":
        x_range = [c["grid"][0], 1.0]  # top probability runs to 1; keep the whole scale
        x_title = "Predicted probability"
        how = "Confidence is defined as the predicted probability of the most likely category."
    else:
        t = CLS[task]["served"].get("threshold") or (0.5 if task == "action_type" else 0.4)
        x_title = f"Distance of the closest label from the {t:.2f} threshold"
        how = ("Confidence is defined as the distance between the closest label's probability and the "
               f"model's threshold ({t:.2f}).")
    note = f"Share of reports at or below each confidence level. {how} The dashed line is the low-confidence cutoff (see About)."
    return panel("Confidence on New Reports", note,
                 styled(fig, 300, xaxis=dict(range=x_range, title=dict(text=x_title, font=dict(size=11, color=INK_2))),
                        yaxis=dict(range=[0, 1.02], tickformat=".0%"),
                        legend=dict(orientation="h", y=-0.3, x=0, font=dict(size=11)),
                        margin=dict(l=0, r=10, t=20, b=70)))


# --- Incident filter panels ----------------------------------------------------------------
def filter_check_panel():
    c = NEW["incident_filter"]["check_2006_2016"]
    groups = [("coded", f"Hand-coded incidents ({c['coded']['n']})"),
              ("uncoded", f"Reports the coders skipped ({c['uncoded']['n']})")]
    fig = go.Figure()
    for key, name, color in [("llm", "Llama-3.3-70B", SERVED), ("action_rule", "Action rule", OTHER)]:
        vals = [c[g][key] / c[g]["n"] for g, _ in groups]
        fig.add_trace(go.Bar(
            y=[lab for _, lab in groups][::-1], x=vals[::-1], name=name, orientation="h",
            marker=dict(color=color, cornerradius=4),
            text=[f"{c[g][key]} of {c[g]['n']}" for g, _ in groups][::-1],
            textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=11),
            customdata=[f"{c[g][key]} of {c[g]['n']}" for g, _ in groups][::-1],
            hovertemplate=f"{name}<br>%{{y}}<br>%{{customdata}} called incidents<extra></extra>"))
    return panel("Checked on 2006–2016", "We took 600 reports from 2006–2016, half of which were deemed by our team "
                 "to be relevant incidents. Llama keeps all but one of those kept by the team, as well as some "
                 "incidents that appear to be ones the coders missed.",
                 styled(fig, 230, barmode="group", bargap=0.3, bargroupgap=0.1,
                        xaxis=dict(range=[0, 1.18], tickformat=".0%"), yaxis=dict(ticksuffix="  "),
                        legend=dict(orientation="h", y=-0.25, x=0, font=dict(size=11), traceorder="reversed"),
                        margin=dict(l=0, r=10, t=10, b=60)))


def filter_kinds_panel():
    b = NEW["incident_filter"]["batch"]
    kinds = b["left_out_by_kind"]
    names = [KIND_NAMES.get(k, k) for k in kinds]
    vals = list(kinds.values())
    fig, kw = hbars(names, vals, [SERVED] * len(vals), lambda v: f"{v:,}",
                    [f"{n}<br>{v:,} reports" for n, v in zip(names, vals)], x_range=[0, max(vals) * 1.15])
    return panel("What Llama Filters Out", "A breakdown of the events Llama filters out from the 2017–2026 SATP "
                 "reports by its own categorization of them. These events are left off the map.",
                 styled(fig, 40 + 24 * len(vals), **kw))


def upper(band):
    """The top of a confidence band: "under 0.60" -> 0.6, "0.60–0.80" -> 0.8, "0.95 and over" -> 1."""
    if band.endswith("and over"):
        return 1.0
    return float(band.split()[-1].split("–")[-1])


def unsure_panel(task):
    """Share of test reports right at each confidence level, and what the low-confidence flag means."""
    c = CLS[task]["served"]["confidence"]
    b = [x for x in c["bands"] if x["n"]]
    cutoff = NEW["confidence"][task]["cutoff"]
    flagged = [x["band"] == "no label passes" or upper(x["band"]) <= cutoff for x in b]
    fig = go.Figure(go.Bar(
        x=[x["band"] for x in b], y=[x["right"] for x in b], width=0.6,
        marker=dict(color=[BLUES[2] if f else SERVED for f in flagged], cornerradius=4),
        text=[f"{x['right']:.0%}" for x in b], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=INK), customdata=[x["n"] for x in b],
        hovertemplate="%{x}<br>%{y:.0%} right of %{customdata} test reports<extra></extra>"))
    x_title = "Predicted probability" if task == "perpetrator" else "Distance of the closest label from the threshold"
    note = "Share of test reports the model gets right at each confidence level. Reports in the light bars are flagged."
    return panel("When the Model Is Unsure", note,
                 styled(fig, 300, yaxis=dict(range=[0, 1.15], tickformat=".0%"),
                        xaxis=dict(showgrid=False, title=dict(text=x_title, font=dict(size=11, color=INK_2))),
                        margin=dict(l=0, r=10, t=20, b=40)))


# --- Geocoding panels --------------------------------------------------------------------
PLACED_AS = {"in": "In a village or town", "near": "Near a village or town", "limits": "Police station limits",
             "off_map": "Not on the map"}
PLACED_COLORS = {"in": BLUES[6], "near": BLUES[4], "limits": BLUES[2], "off_map": "#e4e4e4"}


def placement_panel():
    cov = GEO["coverage"]
    rows = [("hand", "2005–2016, hand-coded"), ("model", "2017–2026, model-coded")]
    fig = go.Figure()
    for key, name in PLACED_AS.items():
        counts = [cov[c][key] if key != "off_map" else cov[c]["n"] - sum(cov[c][r] for r in ("in", "near", "limits"))
                  for c, _ in rows]
        shares = [n / cov[c]["n"] for n, (c, _) in zip(counts, rows)]
        fig.add_trace(go.Bar(
            y=[lab for _, lab in rows][::-1], x=shares[::-1], name=name, orientation="h",
            marker=dict(color=PLACED_COLORS[key]), text=[f"{v:.0%}" for v in shares][::-1],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white" if key in ("in", "near") else INK, size=11),
            customdata=[f"{n:,} of {cov[c]['n']:,}" for n, (c, _) in zip(counts, rows)][::-1],
            hovertemplate=f"{name}<br>%{{y}}<br>%{{customdata}} incidents<extra></extra>"))
    return panel("Where Incidents Are Placed",
                 "Incidents that the pipeline places in a 2011 district, by specificity of location. Incidents where "
                 "the village or town was not mentioned or was uncertain were left off the map.",
                 styled(fig, 190, barmode="stack", bargap=0.35, xaxis=dict(range=[0, 1], visible=False),  # each bar is 100%, labeled inside
                        yaxis=dict(ticksuffix="  "),
                        legend=dict(orientation="h", y=-0.35, x=0, font=dict(size=11), traceorder="normal"),
                        margin=dict(l=0, r=10, t=10, b=60)),
                 wide=True)


def agreement_panel():
    g = GEO["agreement"]["groups"]
    names = [PLACED_AS[x["key"]] for x in g]
    shares = [x["agree"] / x["n"] for x in g]
    colors = [OTHER if x["key"] == "off_map" else SERVED for x in g]
    fig, kw = hbars(names, shares, colors, lambda v: f"{v:.0%}",
                    [f"{n}<br>{x['agree']:,} of {x['n']:,} incidents" for n, x in zip(names, g)], x_range=[0, 1.15])
    fig.data[0].text = [f"{v:.0%} of {x['n']:,}" for v, x in zip(shares, g)][::-1]
    return panel("Agreement With the Coders",
                 "The share of the 2005–2016 incidents where our geocoded place has the same name as the one "
                 "recorded by the coders.",
                 styled(fig, 200, **kw, xaxis_tickformat=".0%"))


def distance_panel():
    v = GEO["validation"]
    m = v["methods"]
    n = v["with_point"]
    names = [x["name"] for x in m]
    shares = [x["within"]["5"] / n for x in m]
    colors = [SERVED if x["key"] == "ours_km" else OTHER for x in m]
    hover = [f"{x['name']}<br>Within 1 km: {x['within']['1']} of {n}<br>Within 5 km: {x['within']['5']} of {n}"
             f"<br>Within 25 km: {x['within']['25']} of {n}<br>Median distance: {x['median_km']} km" for x in m]
    fig, kw = hbars(names, shares, colors, lambda s: f"{s:.0%}", hover, x_range=[0, 1.15])
    fig.data[0].text = [f"{x['within']['5']} of {n}" for x in m][::-1]
    return panel("Distance From Hand-Located Points",
                 f"For {n} incidents we located by hand, the share each method places within 5 km.",
                 styled(fig, 200, **kw, xaxis_tickformat=".0%"))


def geocoding_views():
    cov, agree, val = GEO["coverage"], GEO["agreement"]["on_map"], GEO["validation"]
    shown = sum(cov[c][r] for c in ("hand", "model") for r in ("in", "near", "limits"))
    stats = [(f"{shown:,}", "incidents on the map, 2005–2026"),
             (f"{agree['agree'] / agree['n']:.0%}", "of 2005–2016 points match the coders' village"),
             (f"{val['right']} of {val['n']}", "hand-located incidents placed at the right place")]
    head = html.Div(className="panel wide", children=[
        html.H3("Geocoding"),
        html.Div(className="mv-tiles", children=[
            html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
            for v, k in stats])])
    note = page_note("In our geocoding pipeline, GPT-4o-mini reads each report and names where the incident "
                     "happened while code matches that place to a 2011 Census village or town. The map shows only "
                     "sure matches. The pipeline is preliminary. See the About tab.")
    return [head, placement_panel(), agreement_panel(), distance_panel(), note]


# --- Death panels ------------------------------------------------------------------------
def death_compare_panel(score):
    s = DEATHS["served"]
    rows = [(r["model"], r[score], r["kind"]) for r in DEATHS["paper"] if r[score] is not None]
    served = s["pipeline"]["mae"] if score == "mae" else (
        s["pipeline"]["exact"] if score == "exact" else s["pipeline"]["bins"][-1]["exact"])
    rows.append(("Flan-T5-Large + Llama-3.3-70B at 3+", served, "the models this app runs"))
    lower = score == "mae"
    rows.sort(key=lambda r: r[1] if lower else -r[1])
    fmt = (lambda v: f"{v:.3f}") if lower else (lambda v: f"{v:.1%}")
    fig, kw = hbars([r[0] for r in rows], [r[1] for r in rows],
                    [SERVED if "this app" in r[2] else OTHER for r in rows], fmt,
                    [f"{r[0]}<br>{r[2]}<br>{DEATH_SCORES[score]} {fmt(r[1])}" for r in rows],
                    x_range=[0, max(r[1] for r in rows) * 1.18] if lower else [0, 1.12])
    note = ("Mean absolute error in deaths per report on the test set (lower is better). "
            if lower else f"{DEATH_SCORES[score]} on the test set. ") + \
        "Comparison of fine-tuned Flan-T5-Large, with Llama-3.3-70B counting again at 3+, with other " \
        "fine-tuned and prompted models."
    return panel("Compared With Other Models", note, styled(fig, 40 + 24 * len(rows), **kw))


def death_bins_panel():
    s = DEATHS["served"]
    fig = go.Figure()
    for key, name, color in [("t5_alone", "Flan-T5-Large alone", SECOND),
                             ("pipeline", "with Llama-3.3-70B counting again at 3+", SERVED)]:
        b = s[key]["bins"]
        fig.add_trace(go.Bar(x=[x["bin"] for x in b], y=[x["exact"] for x in b], name=name,
                             marker=dict(color=color, cornerradius=4), text=[f"{x['exact']:.0%}" for x in b],
                             textposition="outside", cliponaxis=False, textfont=dict(size=11, color=INK),
                             customdata=[x["n"] for x in b],
                             hovertemplate=f"{name}<br>%{{x}} deaths, %{{y:.1%}} exact (n = %{{customdata}})<extra></extra>"))
    n = {x["bin"]: x["n"] for x in s["pipeline"]["bins"]}
    fig.update_xaxes(ticktext=[f"{k}<br>n = {v}" for k, v in n.items()], tickvals=list(n))
    d = s["disagree"]
    return panel("By Number of Deaths", [
        "Exact match by the human-coded death count. Flan-T5 is least accurate for large counts, so when it "
        f"counts 3 or more ({s['share_recounted']:.0%} of test reports) Llama counts again and its count is used. ",
        html.B(f"They disagreed on {d['n']} test reports. Llama was right on {d['llama_right']} "
               f"and Flan-T5 on {d['t5_right']}.")],
        styled(fig, 300, barmode="group", bargap=0.3, yaxis=dict(range=[0, 1.15], tickformat=".0%"),
               xaxis=dict(showgrid=False, title=dict(text="Human-coded deaths", font=dict(size=11, color=INK_2))),
               legend=dict(orientation="h", y=-0.3, x=0, font=dict(size=11)), margin=dict(l=0, r=10, t=10, b=80)),
        wide=True)


def death_grid_panel():
    p = DEATHS["served"]["pairs"]
    cap = p["cap"]
    z = np.zeros((cap + 1, cap + 1), dtype=int)
    for c in p["cells"]:
        z[c["true"], c["pred"]] = c["n"]
    ticks = [str(i) for i in range(cap)] + [f"{cap}+"]
    fig = go.Figure(go.Heatmap(
        z=np.where(z > 0, np.log10(np.maximum(z, 1)) + 0.3, np.nan), x=ticks, y=ticks,
        colorscale=[[i / 6, c] for i, c in enumerate(BLUES[1:] + ["#0e3d7e"])], showscale=False, xgap=1, ygap=1,
        text=np.where(z > 0, z.astype(str), ""), texttemplate="%{text}", textfont=dict(size=10),
        customdata=z, hovertemplate="human label %{y}, model's prediction %{x}, %{customdata} reports<extra></extra>"))
    return panel("Confusion Matrix", "Test reports by human-coded and predicted deaths. The diagonal is "
                 "exact, and darker cells hold more reports.",
                 styled(fig, 380, xaxis=dict(title=dict(text="Model's prediction", font=dict(size=11, color=INK_2)),
                                             showgrid=False, type="category"),
                        yaxis=dict(title=dict(text="Human labels", font=dict(size=11, color=INK_2)),
                                   showgrid=False, type="category", scaleanchor="x")))


# --- Callbacks ---------------------------------------------------------------------------
@callback(Output("mv-score", "options"), Output("mv-score", "value"), Output("mv-score-label", "style"),
          Input("mv-task", "value"))
def set_scores(task):
    """The score choices for the model; none (and no heading) for the incident filter."""
    options, value = score_options(task)
    return options, value, ({"display": "none"} if not options else {})


@callback(Output("mv-panels", "children"), Input("mv-task", "value"), Input("mv-score", "value"))
def draw(task, score):
    if task == "geocoding":
        return geocoding_views()
    if task == "relevance":
        f = NEW["incident_filter"]
        c, b = f["check_2006_2016"], f["batch"]
        stats = [(f"{c['coded']['llm']} of {c['coded']['n']}", "hand-coded incidents kept, 2006–2016"),
                 (f"{c['uncoded']['llm']} of {c['uncoded']['n']}", "skipped reports kept, 2006–2016"),
                 (f"{b['incidents']:,} of {b['n']:,}", "2017–2026 reports called incidents")]
        head = html.Div(className="panel wide", children=[
            html.H3("Incident Filter"),
            html.Div(className="mv-tiles", children=[
                html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
                for v, k in stats])])
        note = page_note("In our pipeline, Llama-3.3-70B reads each report with the codebook's definition of an "
                         "incident and says whether it qualifies as an incident. As a fallback, we define a rule "
                         "whereby a report counts as an incident if the action classification model finds at least "
                         "one action.")
        return [head, filter_check_panel(), filter_kinds_panel(), note]
    if task == "deaths":
        if score not in DEATH_SCORES:
            score = "mae"
        p = DEATHS["served"]["pipeline"]
        stats = [(f"{p['mae']:.3f}", "mean absolute error"), (f"{p['exact']:.1%}", "exact match"),
                 (f"{p['bins'][-1]['exact']:.0%}", "exact at 6+ deaths")]
        head = html.Div(className="panel wide", children=[
            html.H3("Deaths"),
            html.Div(className="mv-tiles", children=[
                html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
                for v, k in stats])])
        return [head, death_compare_panel(score), death_grid_panel(), death_bins_panel()]
    if score not in F1_NAMES:
        score = CLS[task]["headline"]
    s = CLS[task]["served"]["metrics"]
    head = CLS[task]["headline"]
    stats = [(f"{s[head]:.3f}", F1_NAMES[head]), (f"{s['macro_f1']:.3f}", "macro F1")]
    if "subset_accuracy" in s:
        stats.append((f"{s['subset_accuracy']:.0%}", "of reports with every label right"))
    tiles = html.Div(className="mv-tiles", children=[
        html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
        for v, k in stats])
    return [html.Div(className="panel wide", children=[
                html.H3(TASKS[task]),
                tiles]),
            compare_panel(task, score), curve_panel(task, score), label_panel(task), error_panel(task),
            confidence_panel(task), unsure_panel(task)]
