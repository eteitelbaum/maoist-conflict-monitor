"""Build client/data/model_views.json, the numbers behind the Model Performance tab.

Reads saved test-set results (several hold SATP text, so none are in this repository):
    python client/make_model_views.py ~/Documents/gw-code-satp/data/satp-production-models ~/Documents/gw-code-satp/code-satp

    <models>/classifiers/{perpetrator,action-type,target-type}-2ep/   served classifiers:
        test_predictions.csv (hand codes, predictions, probabilities; no text), inference_config.json
    <models>/deaths/death_counts_flan-t5-large_predictions.csv          served Flan-T5 on the test set
    <models>/deaths/paper-llm/llama3_8b_l4_test.csv                     test order for the Llama answers
    <models>/deaths/router-llm/deepinfra-Llama-3.3-70B-Instruct/chat/   served Llama's answers
    <code-satp>/papers/classification/results/*_summary.csv, comparison_summary.csv
    <code-satp>/papers/death-counts/results/...                         the papers' model comparisons

Writes only totals (no text, no rows) and checks them against the numbers already reported:
the model READMEs, server/flag_stats.json and the papers' tables. Stops if any check fails.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from classifiers import MARGIN_FLAG, PERPETRATOR_FLAG  # noqa: E402 -- the server's own flag rules

models, code = (Path(a).expanduser() for a in sys.argv[1:3])
CLS = models / "classifiers"
PAPER = code / "papers"
FLAG_STATS = json.loads((HERE.parent / "server" / "flag_stats.json").read_text())


def check(name, ours, theirs, tol=0.0006):
    ok = abs(ours - theirs) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {name}: {ours:.4f} vs reported {theirs:.4f}")
    if not ok:
        sys.exit(f"check failed: {name}")


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def r4(x):
    return round(float(x), 4)


def bands(score, right, edges, names):
    """Share right within each band of a confidence score."""
    out = []
    for lo, hi, name in zip(edges[:-1], edges[1:], names):
        inside = (score >= lo) & (score < hi)
        out.append({"band": name, "n": int(inside.sum()), "right": r4(right[inside].mean()) if inside.any() else None})
    return out


views = {"classification": {}, "deaths": {}}

# ---- Served classifiers: the retrained ConfliBERT models the server loads ----------------------
print("served classifiers")
for task, folder in [("perpetrator", "perpetrator-2ep"), ("action_type", "action-type-2ep"),
                     ("target_type", "target-type-2ep")]:
    d = pd.read_csv(CLS / folder / "test_predictions.csv")
    cfg = json.loads((CLS / folder / "inference_config.json").read_text())
    labels = cfg["labels"]
    rep = cfg["test_metrics"]
    per_label, out = [], {"labels": labels, "n": len(d)}

    if task == "perpetrator":
        T, Y = d["true"].to_numpy(), d["pred"].to_numpy()
        P = d[[f"prob_{lab}" for lab in labels]].to_numpy()
        for lab in labels:
            tp, fp, fn = [int(((T == lab) & (Y == lab)).sum()), int(((T != lab) & (Y == lab)).sum()),
                          int(((T == lab) & (Y != lab)).sum())]
            p, r, f = f1(tp, fp, fn)
            per_label.append({"label": lab, "precision": r4(p), "recall": r4(r), "f1": r4(f), "support": tp + fn})
        sup = np.array([x["support"] for x in per_label])
        f1s = np.array([x["f1"] for x in per_label])
        metrics = {"micro_f1": (T == Y).mean(), "macro_f1": f1s.mean(), "weighted_f1": (f1s * sup).sum() / sup.sum()}
        check("perpetrator accuracy", metrics["micro_f1"], rep["accuracy"])
        check("perpetrator macro F1", metrics["macro_f1"], rep["f1_macro"])
        check("perpetrator weighted F1", metrics["weighted_f1"], rep["f1_weighted"])
        out["confusion"] = [[int(((T == a) & (Y == b)).sum()) for b in labels] for a in labels]  # rows: hand-coded
        right = T == Y
        top = P.max(axis=1)
        flag = top < PERPETRATOR_FLAG
        out["confidence"] = {"score": "top probability",
                             "bands": bands(top, right, [0, 0.6, 0.8, 0.95, 1.01],
                                            ["under 0.60", "0.60–0.80", "0.80–0.95", "0.95 and over"])}
    else:
        T = d[[f"true_{lab}" for lab in labels]].to_numpy().astype(int)
        Y = d[[f"pred_{lab}" for lab in labels]].to_numpy().astype(int)
        P = d[[f"prob_{lab}" for lab in labels]].to_numpy()
        for j, lab in enumerate(labels):
            tp, fp, fn = [int((T[:, j] & Y[:, j]).sum()), int(((1 - T[:, j]) & Y[:, j]).sum()),
                          int((T[:, j] & (1 - Y[:, j])).sum())]
            p, r, f = f1(tp, fp, fn)
            per_label.append({"label": lab, "precision": r4(p), "recall": r4(r), "f1": r4(f), "support": tp + fn,
                              "tp": tp, "fp": fp, "fn": fn})
        sup = np.array([x["support"] for x in per_label])
        f1s = np.array([x["f1"] for x in per_label])
        metrics = {"micro_f1": f1((T & Y).sum(), ((1 - T) & Y).sum(), (T & (1 - Y)).sum())[2],
                   "macro_f1": f1s.mean(), "weighted_f1": (f1s * sup).sum() / sup.sum(),
                   "subset_accuracy": (T == Y).all(axis=1).mean()}
        for k in ["micro_f1", "macro_f1", "subset_accuracy"]:
            check(f"{task} {k}", metrics[k], rep[k])
        right = (T == Y).all(axis=1)
        gap = np.abs(P - cfg["threshold"]).min(axis=1)  # the closest call in each report
        none = Y.sum(axis=1) == 0
        flag = (gap < MARGIN_FLAG) | none
        b = bands(np.where(none, -1, gap), right, [0, 0.1, 0.2, 0.3, 1.01],
                  ["under 0.10", "0.10–0.20", "0.20–0.30", "0.30 and over"])
        b.insert(0, {"band": "no label passes", "n": int(none.sum()), "right": r4(right[none].mean())})
        out["threshold"] = cfg["threshold"]
        out["confidence"] = {"score": "closest label's distance from the threshold", "bands": b}

    fs = FLAG_STATS[task]
    check(f"{task} share flagged", flag.mean(), fs["share_flagged"])
    check(f"{task} right when flagged", right[flag].mean(), fs["right_when_flagged"])
    check(f"{task} right when not flagged", right[~flag].mean(), fs["right_when_not_flagged"])
    out["confidence"]["flagged"] = {"share": r4(flag.mean()), "right_flagged": r4(right[flag].mean()),
                                    "right_not_flagged": r4(right[~flag].mean()),
                                    "misses_caught": r4((flag & ~right).sum() / (~right).sum())}
    out["metrics"] = {k: r4(v) for k, v in metrics.items()}
    out["per_label"] = per_label
    views["classification"][task] = {"served": out}

# ---- The classification paper: six encoders at six training sizes, and the GPT baselines -------
print("classification paper")
paper_files = {"perpetrator": "perpetrator_summary.csv", "action_type": "actiontype_test1_summary.csv",
               "target_type": "targettype_test1_summary.csv"}
llm = pd.read_csv(PAPER / "classification" / "results" / "comparison_summary.csv")
for task, f in paper_files.items():
    s = pd.read_csv(PAPER / "classification" / "results" / f)
    if task == "perpetrator":
        s = s.assign(micro_f1=s.eval_accuracy, macro_f1=s.eval_f1_macro, weighted_f1=s.eval_f1_weighted)
    else:
        s = s.assign(micro_f1=s.test_micro_f1, macro_f1=s["test_macro avg_f1-score"],
                     weighted_f1=s["test_weighted avg_f1-score"])
    rows = [{"model": r.model_label, "fraction": float(r.fraction_raw), "train_n": int(r.subset_size),
             **{k: r4(getattr(r, k)) for k in ["micro_f1", "macro_f1", "weighted_f1"]}} for r in s.itertuples()]
    full = s[(s.fraction_raw == 1) & (s.model_label == "ConfliBERT")].iloc[0]
    served = views["classification"][task]["served"]["metrics"]
    headline = "weighted_f1" if task == "perpetrator" else "micro_f1"
    # the retrained model, against the paper's ConfliBERT on all the training data
    check(f"{task} served vs paper ConfliBERT ({headline})", served[headline], full[headline], tol=0.007)
    g = llm[llm.task == task]
    # F1 for each label, every model: ConfliBERT is the served model, the rest the paper's runs
    labels = views["classification"][task]["served"]["labels"]
    served_f1 = {r["label"]: r["f1"] for r in views["classification"][task]["served"]["per_label"]}
    cols = {lab: (f"{lab}_f1-score" if task == "perpetrator" else f"test_{lab}_f1-score") for lab in labels}
    by_model = [("ConfliBERT", [served_f1[lab] for lab in labels])]
    top = s[s.fraction_raw == 1].set_index("model_label")
    for m in ["BERT", "DistilBERT", "ELECTRA", "RoBERTa", "XLNet"]:
        by_model.append((m, [r4(top.loc[m, cols[lab]]) for lab in labels]))
    prefix = {"perpetrator": "perpetrator", "action_type": "actiontype", "target_type": "targettype"}[task]
    # the paper's figures use one prompted baseline, GPT-4.1 mini few-shot (the rest are in an appendix)
    for name, key in [("GPT-4.1-mini", "gpt41mini")]:
        for mode, short in [("fewshot", "few-shot")]:
            m = json.loads((PAPER / "classification" / "results" / f"{prefix}_{key}_{mode}_metrics.json").read_text())
            row = g[(g.model == name) & (g["mode"] == mode)].iloc[0]
            check(f"{task} {name} {mode} file matches the paper's table", m["macro_f1"], row.macro_f1, tol=1e-9)
            by_model.append((f"GPT-4.1 mini {short}", [r4(m["per_label"][lab]["f1-score"]) for lab in labels]))
    views["classification"][task]["f1_by_model"] = {"models": [m for m, _ in by_model],
                                                    "f1": [v for _, v in by_model]}
    views["classification"][task].update({
        "headline": headline,
        "paper": rows,
        "paper_llms": [{"model": r.model, "mode": r.mode, **{k: r4(getattr(r, k))
                        for k in ["micro_f1", "macro_f1", "weighted_f1"]}} for r in g[(g.model == "GPT-4.1-mini") & (g["mode"] == "fewshot")].itertuples()],
    })

# ---- Deaths: the served pipeline (Flan-T5-Large, Llama-3.3-70B recounting at 3+) ---------------
print("deaths")
D = models / "deaths"
t5 = pd.read_csv(D / "death_counts_flan-t5-large_predictions.csv")[["incident_number", "true_label", "prediction"]]
order = pd.read_csv(D / "paper-llm" / "llama3_8b_l4_test.csv")[["incident_number"]]
ans = D / "router-llm" / "deepinfra-Llama-3.3-70B-Instruct" / "chat"
order["llama"] = [json.loads((ans / f"test-{i}.json").read_text())["count"] for i in range(len(order))]
m = t5.merge(order, on="incident_number", validate="one_to_one")
assert len(m) == 859 and m.llama.notna().all()
y, a = m.true_label.to_numpy(), m.prediction.to_numpy()
pipe = np.where(a >= 3, m.llama.to_numpy().astype(int), a)
check("T5 alone MAE (paper 0.156)", np.abs(a - y).mean(), 0.1560)
check("T5 alone exact (paper 0.950)", (a == y).mean(), 0.9499)
check("T5 + Llama-70B at 3+ MAE (server README 0.104)", np.abs(pipe - y).mean(), 0.104)
check("T5 + Llama-70B at 3+ exact (server README 0.959)", (pipe == y).mean(), 0.959)

BINS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3–5", 3, 5), ("6+", 6, 10**6)]


def summarize(pred):
    err = np.abs(pred - y)
    return {"mae": r4(err.mean()), "exact": r4((pred == y).mean()), "within_1": r4((err <= 1).mean()),
            "bins": [{"bin": name, "n": int(((y >= lo) & (y <= hi)).sum()),
                      "mae": r4(err[(y >= lo) & (y <= hi)].mean()),
                      "exact": r4((pred == y)[(y >= lo) & (y <= hi)].mean())} for name, lo, hi in BINS]}


cap = 12  # pairs above this go in one "12+" cell, so the grid stays readable
pairs = pd.Series(list(zip(np.minimum(y, cap), np.minimum(pipe, cap)))).value_counts()
views["deaths"]["served"] = {
    "n": len(m), "cutoff": 3, "share_recounted": r4((a >= 3).mean()),
    "pipeline": summarize(pipe), "t5_alone": summarize(a),
    "disagree": {"n": int(((a >= 3) & (m.llama != a)).sum()),
                 "llama_right": int(((a >= 3) & (m.llama != a) & (m.llama == y)).sum()),
                 "t5_right": int(((a >= 3) & (m.llama != a) & (a == y)).sum())},
    "pairs": {"cap": cap, "cells": [{"true": int(t), "pred": int(p), "n": int(n)} for (t, p), n in pairs.items()]},
}

R = PAPER / "death-counts" / "results"
seq = pd.read_csv(R / "death-counts-seq2seq" / "death_counts_metrics_combined_overall.csv")
seq_bins = pd.read_csv(R / "death-counts-seq2seq" / "death_counts_metrics_combined_bins.csv")
check("paper table: Flan-T5-Large MAE", seq.set_index("Model").loc["flan-t5-large", "mae"], np.abs(a - y).mean())
llms = pd.read_csv(R / "death-counts-llms" / "model_comparison.csv")
rare = pd.read_csv(R / "rare-bins" / "llms" / "llm_rare_bin_results.csv")
l4 = rare[rare.Strategy.str.startswith("L4")].iloc[0]
NAMES = {"nt5-small": "NT5-small", "indicbart": "IndicBART", "conflibert-poisson": "ConfliBERT (Poisson)",
         "mt5-base": "mT5-base", "flan-t5-base": "Flan-T5-Base", "flan-t5-large": "Flan-T5-Large",
         "flan-t5-xl-lora": "Flan-T5-XL-QLoRA", "llama3_8b": "Llama-3.1-8B", "mistral_7b": "Mistral-7B",
         "mixtral_8x7b": "Mixtral-8×7B", "gpt4o_mini": "GPT-4o-mini"}
PAPER_LLMS = ["llama3_8b", "mistral_7b", "mixtral_8x7b", "gpt4o_mini"]  # the paper's LLM table
merged = pd.read_csv(R / "death-counts-llms" / "merged_results.csv")
six = merged.true_label >= 6


def six_exact(name):
    b = seq_bins[(seq_bins.Model == name) & (seq_bins.Bin == "6+")]
    return r4(b.exact_match.iloc[0]) if len(b) else None


views["deaths"]["paper"] = (
    [{"model": NAMES[r.Model], "kind": "fine-tuned", "mae": r4(r.mae), "exact": r4(r.exact_match),
      "exact_6plus": six_exact(r.Model)} for r in seq.itertuples()]
    + [{"model": NAMES[r.Model], "kind": "prompted, no examples", "mae": r4(r.MAE), "exact": r4(r._5),
        "exact_6plus": r4((merged.loc[six, f"{r.Model}_pred"] == merged.loc[six, "true_label"]).mean())}
       for r in llms.itertuples() if r.Model in PAPER_LLMS]
    + [{"model": "Llama-3.1-8B, few-shot (L4)", "kind": "prompted, nine examples", "mae": r4(l4["Overall MAE"]),
        "exact": None, "exact_6plus": r4(l4["Exact 6+ (%)"] / 100)}])

paper_six = {"Llama-3.1-8B": 0.789, "Mistral-7B": 0.789, "Mixtral-8×7B": 0.842, "GPT-4o-mini": 0.842}
for r in views["deaths"]["paper"]:
    if r["model"] in paper_six:
        check(f"paper: {r['model']} exact at 6+", r["exact_6plus"], paper_six[r["model"]], tol=0.0006)

path = HERE / "data" / "model_views.json"
path.write_text(json.dumps(views, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
