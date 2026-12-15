"""Build client/data/new_report_views.json: how the models do on new reports (Model Performance tab).

Two views, totals only (no text, no rows):
  confidence      for actor, action and target, the share of reports at or below each confidence
                  level, on the held-out test set and on the 2017-2026 reports the incident filter
                  calls incidents, with the share flagged as low confidence in each
  incident_filter the filter's check on 2006-2016 entries (server/check_relevance.py) and the kinds
                  of 2017-2026 reports it leaves out

Reads files outside the repository:
    python client/make_new_report_views.py \\
        --classifiers ~/Documents/gw-code-satp/data/satp-production-models/classifiers \\
        --scrape ~/Documents/gw-code-satp/data/satp-scrape \\
        --relevance-test ~/Documents/gw-code-satp/data/satp-relevance-test

    <classifiers>/{perpetrator,action-type,target-type}-2ep/test_predictions.csv, inference_config.json
    <scrape>/coded.jsonl, relevance_v<N>.jsonl         the 2017-2026 batch (batch/code_entries.py)
    <relevance-test>/results_v<N>.csv                  the 2006-2016 check (no text)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from classifiers import MARGIN_FLAG, PERPETRATOR_FLAG  # noqa: E402
from llm_relevance import PROMPT_VERSION  # noqa: E402

FOLDERS = {"perpetrator": "perpetrator-2ep", "action_type": "action-type-2ep", "target_type": "target-type-2ep"}


def r4(x):
    return round(float(x), 4)


def ecdf(values, grid):
    """Share of values at or below each grid point."""
    v = np.sort(np.asarray(values))
    return [r4(np.searchsorted(v, g, side="right") / len(v)) for g in grid]


def scores(probs, threshold, inclusive=False):
    """(confidence score, flagged) for each report. probs: one row per report, one column per label.
    threshold None: single-label, the score is the top probability. Otherwise the score is the
    closest label's distance from the threshold, and a report with no label passing is flagged too."""
    probs = np.asarray(probs, dtype=float)
    if threshold is None:
        top = probs.max(axis=1)
        return top, top < PERPETRATOR_FLAG
    margin = np.abs(probs - threshold).min(axis=1)
    none_pass = ~((probs >= threshold) if inclusive else (probs > threshold)).any(axis=1)
    return margin, (margin < MARGIN_FLAG) | none_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifiers", type=Path, required=True)
    ap.add_argument("--scrape", type=Path, required=True)
    ap.add_argument("--relevance-test", type=Path, required=True)
    a = ap.parse_args()
    cls, scrape, rtest = (p.expanduser() for p in (a.classifiers, a.scrape, a.relevance_test))

    coded = {}
    for line in (scrape / "coded.jsonl").read_text().splitlines():
        r = json.loads(line)
        coded[r["entry_id"]] = r["coding"]
    rel = {}
    for line in (scrape / f"relevance_v{PROMPT_VERSION}.jsonl").read_text().splitlines():
        r = json.loads(line)
        rel[r["entry_id"]] = r
    new = [c for i, c in coded.items() if rel.get(i, {}).get("incident")]

    views = {"confidence": {}, "incident_filter": {}}
    for task, folder in FOLDERS.items():
        cfg = json.loads((cls / folder / "inference_config.json").read_text())
        labels = cfg["labels"]
        test = pd.read_csv(cls / folder / "test_predictions.csv")[[f"prob_{lab}" for lab in labels]].to_numpy()
        threshold = None if task == "perpetrator" else cfg["threshold"]
        new_p = np.array([[c[task]["probabilities"][lab] for lab in labels] for c in new])
        inclusive = ">=" in cfg.get("decision", "")  # as server/classifiers.py: > for action, >= for target
        t_score, t_flag = scores(test, threshold, inclusive)
        n_score, n_flag = scores(new_p, threshold, inclusive)
        # the server's own flag on the new reports must match the rule recomputed here
        server_flag = np.array([c[task]["low_confidence"] for c in new])
        assert (server_flag == n_flag).all(), task
        if threshold is None:
            grid, cutoff = np.round(np.arange(0.3, 1.0001, 0.01), 2), PERPETRATOR_FLAG
            score = "top probability"
        else:
            hi = max(threshold, 1 - threshold)
            grid, cutoff = np.round(np.arange(0, hi + 0.0001, 0.01), 2), MARGIN_FLAG
            score = f"closest label's distance from the {threshold:.2f} threshold"
        views["confidence"][task] = {
            "score": score, "cutoff": cutoff, "grid": grid.tolist(),
            "test": {"n": len(t_score), "ecdf": ecdf(t_score, grid), "flagged": round(float(t_flag.mean()), 6)},
            "new": {"n": len(n_score), "ecdf": ecdf(n_score, grid), "flagged": round(float(n_flag.mean()), 6)},
        }
        print(f"{task}: flagged {t_flag.mean():.1%} of {len(t_score)} test reports, "
              f"{n_flag.mean():.1%} of {len(n_score)} new reports")

    res = pd.read_csv(rtest / f"results_v{PROMPT_VERSION}.csv")
    check = {}
    for group in ("coded", "uncoded"):
        g = res[res.group == group]
        check[group] = {"n": len(g), "llm": int(g.llm.sum()), "action_rule": int(g.action.sum())}
    kinds = pd.Series([r["kind"] for i, r in rel.items() if i in coded and r.get("incident") is False])
    views["incident_filter"] = {
        "prompt_version": PROMPT_VERSION,
        "check_2006_2016": check,
        "batch": {"n": len(coded), "incidents": len(new),
                  "action_rule_incidents": sum(bool(c["action_type"]["labels"]) for c in coded.values()),
                  "left_out_by_kind": {k: int(v) for k, v in kinds.value_counts().items()}},
    }
    print(json.dumps(views["incident_filter"], indent=1))
    out = HERE / "data" / "new_report_views.json"
    out.write_text(json.dumps(views, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
