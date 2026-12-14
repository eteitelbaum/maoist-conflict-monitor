"""The "Model performance" tab: how the served models do on held-out test sets.

Every number comes from data/model_views.json, written by make_model_views.py from the saved
test-set predictions and the papers' result tables (totals only, no report text).
"""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from coder import GRID, INK, INK_2, NOT_PICKED, PICKED, pretty

V = json.loads((Path(__file__).parent / "data" / "model_views.json").read_text())
CLS, DEATHS = V["classification"], V["deaths"]

SERVED = PICKED            # the model this app runs
OTHER = "#9a9a9a"          # the papers' other models
SECOND = "#f47230"         # a second series (palette slot 2)
BLUES = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]  # sequential

TASKS = {"perpetrator": "Actor", "action_type": "Action", "target_type": "Target",
         "deaths": "Deaths"}
F1_NAMES = {"micro_f1": "micro F1", "macro_f1": "macro F1", "weighted_f1": "weighted F1"}
DEATH_SCORES = {"mae": "Mean absolute error", "exact": "Exact match", "exact_6plus": "Exact match at 6+ deaths"}


def cap(text):
    return text[0].upper() + text[1:]


def score_options(task):
    if task == "deaths":
        return [{"label": v, "value": k} for k, v in DEATH_SCORES.items()], "mae"
    head = CLS[task]["headline"]
    other = "macro_f1"
    return [{"label": f"{cap(F1_NAMES[head])} (the paper's score)", "value": head},
            {"label": "Macro F1 (each label counts equally)", "value": other}], head


# --- Layout ------------------------------------------------------------------------------
def layout():
    return html.Div(className="body", children=[
        html.Div(className="sidebar", children=[
            html.Label("Model", className="ctl"),
            dcc.RadioItems(id="mv-task", options=[{"label": v, "value": k} for k, v in TASKS.items()],
                           value="perpetrator"),
            html.Label("Score", className="ctl"),
            dcc.RadioItems(id="mv-score"),
            html.P(className="note", children=[
                "All scores are on held-out test sets the models never saw: about 990 hand-coded "
                "reports from 2005–2016 for the classifiers, and 859 armed assaults and bombings "
                "for deaths."]),
            html.P(className="note", children=[
                html.B("This app's models. "),
                "The classifiers are ConfliBERT, retrained with the classification paper's settings "
                "(within 0.007 of the paper's scores). Deaths: the death-count paper's Flan-T5-Large, "
                "with Llama-3.3-70B counting again when Flan-T5 finds 3 or more."]),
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
    rows = [(f"{r['model']}", r[score], "fine-tuned in the paper") for r in t["paper"] if r["fraction"] == 1]
    rows += [(f"{r['model']}, {'few-shot' if r['mode'] == 'fewshot' else 'zero-shot'}", r[score],
              "prompted in the paper") for r in t["paper_llms"]]
    rows.append(("ConfliBERT, retrained (this app)", t["served"]["metrics"][score], "the model this app runs"))
    rows.sort(key=lambda r: -r[1])
    names = [("● " if "this app" in r[0] else "") + r[0] for r in rows]
    fig, kw = hbars(names, [r[1] for r in rows], [SERVED if "this app" in r[0] else OTHER for r in rows],
                    lambda v: f"{v:.3f}", [f"{r[0]}<br>{r[2]}<br>{F1_NAMES[score]} {r[1]:.3f}" for r in rows],
                    x_range=[0, 1.08])
    return panel("Compared with other models", f"{cap(F1_NAMES[score])} on the test set. Gray: the "
                 "classification paper's fine-tuned encoders (all training data) and prompted GPT models.",
                 styled(fig, 40 + 24 * len(rows), **kw))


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
    sizes = sorted({(r["train_n"], r["fraction"]) for r in t["paper"]})
    fig.update_xaxes(tickvals=[n for n, _ in sizes], ticktext=[f"{n:,}<br>{f:.0%}" for n, f in sizes])
    last = sizes[-1][0]
    end = [r for r in t["paper"] if r["model"] == "ConfliBERT" and r["train_n"] == last][0]
    fig.add_annotation(x=np.log10(last), y=end[score], text="ConfliBERT", showarrow=False, xanchor="left",
                       xshift=8, font=dict(color=INK, size=11))
    return panel("With less training data", f"{cap(F1_NAMES[score])} when each encoder in the paper "
                 "is trained on 3% to 100% of the training reports. Blue: ConfliBERT, the model this app "
                 "retrained. Gray: BERT, DistilBERT, ELECTRA, RoBERTa and XLNet (hover for names).",
                 styled(fig, 300, showlegend=False,
                        xaxis=dict(type="log", title=dict(text="training reports (share of all)", font=dict(size=11, color=INK_2))),
                        yaxis=dict(range=[0, 1.02])))


def label_panel(task):
    s = CLS[task]["served"]
    rows = sorted(s["per_label"], key=lambda r: -r["f1"])
    names = [f"{pretty(r['label'])} ({r['support']})" for r in rows]
    fig, kw = hbars(names, [r["f1"] for r in rows], [SERVED] * len(rows), lambda v: f"{v:.2f}",
                    [f"{pretty(r['label'])}: F1 {r['f1']:.2f}<br>precision {r['precision']:.2f}, recall "
                     f"{r['recall']:.2f}<br>{r['support']} test reports have it" for r in rows], x_range=[0, 1.1])
    return panel("By label", "F1 for each label, with the number of test reports that have it in brackets. "
                 "Rare labels score lower and vary more.", styled(fig, 40 + 26 * len(rows), **kw))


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
            hovertemplate="Hand-coded %{y}, model said %{x}<br>%{text}<extra></extra>"))
        graph = styled(fig, 280, xaxis=dict(title=dict(text="the model said", font=dict(size=11, color=INK_2)),
                                            side="top", showgrid=False),
                       yaxis=dict(title=dict(text="hand-coded", font=dict(size=11, color=INK_2)),
                                  autorange="reversed", showgrid=False))
        return panel("Where it goes wrong", "Test reports by hand-coded and predicted perpetrator; the "
                     "share is of each hand-coded row. The diagonal is right.", graph)
    rows = sorted(s["per_label"], key=lambda r: -(r["fn"] + r["fp"]))
    names = [pretty(r["label"]) for r in rows][::-1]
    fig = go.Figure()
    for key, name, color in [("fn", "missed (coders gave it, the model did not)", SECOND),
                             ("fp", "false alarm (the model gave it, coders did not)", SERVED)]:
        fig.add_trace(go.Bar(y=names, x=[r[key] for r in rows][::-1], orientation="h", name=name,
                             marker=dict(color=color, cornerradius=4), text=[r[key] for r in rows][::-1],
                             textposition="outside", cliponaxis=False, textfont=dict(size=11, color=INK),
                             hovertemplate="%{y}: %{x} " + name.split(" (")[0] + "<extra></extra>"))
    graph = styled(fig, 80 + 34 * len(rows), barmode="group", bargap=0.3, bargroupgap=0.1,
                   legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=11)),
                   margin=dict(l=0, r=40, t=10, b=60), yaxis=dict(ticksuffix="  "))
    return panel("Where it goes wrong", f"Test reports where a label was missed or added, at the "
                 f"{s['threshold']:.2f} threshold.", graph)


def confidence_panel(task):
    c = CLS[task]["served"]["confidence"]
    b = [x for x in c["bands"] if x["n"]]
    fig = go.Figure(go.Bar(
        x=[x["band"] for x in b], y=[x["right"] for x in b], width=0.6, marker=dict(color=SERVED, cornerradius=4),
        text=[f"{x['right']:.0%}<br>n = {x['n']}" for x in b], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=INK),
        hovertemplate="%{x}: %{y:.0%} right<br>%{customdata} test reports<extra></extra>",
        customdata=[x["n"] for x in b]))
    f = c["flagged"]
    rule = ("its top probability is under 0.80" if task == "perpetrator"
            else "a label's probability is within 0.20 of the threshold, or no label passes it")
    return panel("When the model is unsure", [
        f"Share of test reports coded entirely right, by {c['score']}. The “Code a report” tab flags a "
        f"report as low confidence when {rule}: ",
        html.B(f"{f['share']:.0%} of test reports are flagged; they are right {f['right_flagged']:.0%} of the "
               f"time, against {f['right_not_flagged']:.0%} for the rest, and the flag catches "
               f"{f['misses_caught']:.0%} of the mistakes."),
        " (The cutoffs were chosen on these same test sets.)"],
        styled(fig, 280, yaxis=dict(range=[0, 1.15], tickformat=".0%"), xaxis=dict(showgrid=False)))


# --- Death panels ------------------------------------------------------------------------
def death_compare_panel(score):
    s = DEATHS["served"]
    rows = [(r["model"], r[score], r["kind"]) for r in DEATHS["paper"] if r[score] is not None]
    served = s["pipeline"]["mae"] if score == "mae" else (
        s["pipeline"]["exact"] if score == "exact" else s["pipeline"]["bins"][-1]["exact"])
    rows.append(("Flan-T5-large + Llama-3.3-70B at 3+ (this app)", served, "the pipeline this app runs"))
    lower = score == "mae"
    rows.sort(key=lambda r: r[1] if lower else -r[1])
    fmt = (lambda v: f"{v:.3f}") if lower else (lambda v: f"{v:.1%}")
    fig, kw = hbars([("● " if "this app" in r[0] else "") + r[0] for r in rows], [r[1] for r in rows],
                    [SERVED if "this app" in r[0] else OTHER for r in rows], fmt,
                    [f"{r[0]}<br>{r[2]}<br>{DEATH_SCORES[score]}: {fmt(r[1])}" for r in rows],
                    x_range=[0, max(r[1] for r in rows) * 1.18] if lower else [0, 1.12])
    note = ("Mean absolute error in deaths per report (lower is better). " if lower else
            f"{DEATH_SCORES[score]} (higher is better). ") + \
        "Gray: the death-count paper's fine-tuned and prompted models; some report only some scores."
    return panel("Compared with other models", note, styled(fig, 40 + 24 * len(rows), **kw))


def death_bins_panel():
    s = DEATHS["served"]
    fig = go.Figure()
    for key, name, color in [("t5_alone", "Flan-T5-large alone", SECOND),
                             ("pipeline", "with Llama-3.3-70B counting again at 3+ (this app)", SERVED)]:
        b = s[key]["bins"]
        fig.add_trace(go.Bar(x=[x["bin"] for x in b], y=[x["exact"] for x in b], name=name,
                             marker=dict(color=color, cornerradius=4), text=[f"{x['exact']:.0%}" for x in b],
                             textposition="outside", cliponaxis=False, textfont=dict(size=11, color=INK),
                             customdata=[x["n"] for x in b],
                             hovertemplate=f"{name}<br>%{{x}} deaths: %{{y:.1%}} exact (n = %{{customdata}})<extra></extra>"))
    n = {x["bin"]: x["n"] for x in s["pipeline"]["bins"]}
    fig.update_xaxes(ticktext=[f"{k}<br>n = {v}" for k, v in n.items()], tickvals=list(n))
    d = s["disagree"]
    return panel("By number of deaths", [
        "Exact match by the hand-coded death count. Flan-T5 is least accurate for large counts, so when it "
        f"counts 3 or more ({s['share_recounted']:.0%} of test reports) Llama counts again and its count is used. ",
        html.B(f"They disagreed on {d['n']} test reports: Llama was right on {d['llama_right']}, "
               f"Flan-T5 on {d['t5_right']}.")],
        styled(fig, 300, barmode="group", bargap=0.3, yaxis=dict(range=[0, 1.15], tickformat=".0%"),
               xaxis=dict(showgrid=False, title=dict(text="hand-coded deaths", font=dict(size=11, color=INK_2))),
               legend=dict(orientation="h", y=-0.3, x=0, font=dict(size=11)), margin=dict(l=0, r=10, t=10, b=80)))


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
        customdata=z, hovertemplate="hand-coded %{y}, model %{x}: %{customdata} reports<extra></extra>"))
    return panel("Every test report", "Hand-coded deaths against this app's count, 859 test reports. Cells "
                 "on the diagonal are exact; darker cells hold more reports.",
                 styled(fig, 380, xaxis=dict(title=dict(text="this app's count", font=dict(size=11, color=INK_2)),
                                             showgrid=False, type="category"),
                        yaxis=dict(title=dict(text="hand-coded", font=dict(size=11, color=INK_2)),
                                   showgrid=False, type="category", scaleanchor="x")))


# --- Callbacks ---------------------------------------------------------------------------
@callback(Output("mv-score", "options"), Output("mv-score", "value"), Input("mv-task", "value"))
def set_scores(task):
    return score_options(task)


@callback(Output("mv-panels", "children"), Input("mv-task", "value"), Input("mv-score", "value"))
def draw(task, score):
    if task == "deaths":
        if score not in DEATH_SCORES:
            score = "mae"
        p = DEATHS["served"]["pipeline"]
        stats = [(f"{p['mae']:.3f}", "mean absolute error"), (f"{p['exact']:.1%}", "exact match"),
                 (f"{p['bins'][-1]['exact']:.0%}", "exact at 6+ deaths")]
        head = html.Div(className="panel wide", children=[
            html.H3(["Deaths", html.Span(f"{DEATHS['served']['n']} test reports", className="mv-sub")]),
            html.Div(className="mv-tiles", children=[
                html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
                for v, k in stats])])
        return [head, death_compare_panel(score), death_bins_panel(), death_grid_panel()]
    if score not in F1_NAMES:
        score = CLS[task]["headline"]
    s = CLS[task]["served"]["metrics"]
    head = CLS[task]["headline"]
    stats = [(f"{s[head]:.3f}", F1_NAMES[head] + " (the paper's score)"), (f"{s['macro_f1']:.3f}", "macro F1")]
    if "subset_accuracy" in s:
        stats.append((f"{s['subset_accuracy']:.0%}", "of reports with every label right"))
    tiles = html.Div(className="mv-tiles", children=[
        html.Div(className="stat", children=[html.Div(v, className="big"), html.Div(k, className="note")])
        for v, k in stats])
    return [html.Div(className="panel wide", children=[
                html.H3([TASKS[task], html.Span(f"{CLS[task]['served']['n']} test reports", className="mv-sub")]),
                tiles]),
            compare_panel(task, score), curve_panel(task, score), label_panel(task), error_panel(task),
            confidence_panel(task)]
