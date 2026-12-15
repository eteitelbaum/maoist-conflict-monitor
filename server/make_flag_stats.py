"""Score the low-confidence flags on each model's test set and write flag_stats.json.

Reads the test predictions saved by train_production.py (probabilities and hand codes,
no report text), which are not in this repository:
    python server/make_flag_stats.py ~/Documents/gw-code-satp/data/satp-production-models/classifiers

For each task: the share of test incidents flagged, the share of misses the flag catches,
and how often flagged and unflagged incidents are right. Note the flag cutoffs were chosen
by looking at these same test sets, so the numbers describe the flags rather than test them.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from classifiers import MARGIN_FLAG, PERPETRATOR_FLAG

root = Path(sys.argv[1]).expanduser()
out = {}

p = pd.read_csv(root / "perpetrator-2ep" / "test_predictions.csv")
miss = (p["true"] != p["pred"]).to_numpy()
flag = (p.filter(like="prob_").max(axis=1) < PERPETRATOR_FLAG).to_numpy()
out["perpetrator"] = (flag, miss)

for task, folder in [("action_type", "action-type-2ep"), ("target_type", "target-type-2ep")]:
    d = pd.read_csv(root / folder / "test_predictions.csv")
    cfg = json.loads((root / folder / "inference_config.json").read_text())
    labels = cfg["labels"]
    P = d[[f"prob_{lab}" for lab in labels]].to_numpy()
    T = d[[f"true_{lab}" for lab in labels]].to_numpy()
    Y = d[[f"pred_{lab}" for lab in labels]].to_numpy()
    miss = (T != Y).any(axis=1)
    flag = (np.abs(P - cfg["threshold"]) < MARGIN_FLAG).any(axis=1) | (Y.sum(axis=1) == 0)
    out[task] = (flag, miss)

stats = {}
for task, (flag, miss) in out.items():
    stats[task] = {
        "test_incidents": int(len(flag)),
        "share_flagged": round(float(flag.mean()), 4),
        "share_of_misses_flagged": round(float((flag & miss).sum() / miss.sum()), 4),
        "right_when_flagged": round(float((~miss[flag]).mean()), 4),
        "right_when_not_flagged": round(float((~miss[~flag]).mean()), 4),
        "note": "right = every label correct; cutoffs chosen on this test set",
    }

path = Path(__file__).resolve().parent / "flag_stats.json"
path.write_text(json.dumps(stats, indent=2) + "\n")
print(json.dumps(stats, indent=2))
