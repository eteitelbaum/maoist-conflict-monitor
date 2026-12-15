"""Check the deaths model against the paper run's saved test predictions.

Needs the predictions file (it holds SATP text, so it is not in this repository):
    python server/check_deaths.py ~/Documents/gw-code-satp/data/satp-production-models/deaths/death_counts_flan-t5-large_predictions.csv \
        --model ~/Documents/gw-code-satp/data/satp-production-models/deaths/flan-t5-large
Reports how many raw outputs and counts are identical, and the test metrics.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from deaths import DeathCounter

ap = argparse.ArgumentParser()
ap.add_argument("predictions", type=Path)
ap.add_argument("--model", help="Hub repo or local folder (default: the Hub model)")
ap.add_argument("--n", type=int, default=0, help="first N incidents only (0 = all)")
args = ap.parse_args()

saved = pd.read_csv(args.predictions.expanduser())
if args.n:
    saved = saved.head(args.n)
counter = DeathCounter(str(Path(args.model).expanduser()) if args.model else None)
start = time.time()
results = counter.count(saved["incident_summary"].tolist())
secs = time.time() - start

pred = np.array([r[0] for r in results])
raw = [r[1] for r in results]
true = saved["true_label"].to_numpy()
same_raw = np.mean([a.strip() == str(b).strip() for a, b in zip(raw, saved["raw_output"])])
same = np.mean(pred == saved["prediction"].to_numpy())
print(f"{len(saved)} test incidents in {secs:.0f} s ({secs / len(saved):.2f} s each)")
print(f"identical raw output: {same_raw:.1%}; identical count: {same:.1%}")
print(f"MAE {np.abs(pred - true).mean():.3f} (paper 0.156); exact {np.mean(pred == true):.3f} (paper 0.950)")
six = true >= 6
print(f"6+ deaths: exact {np.mean(pred[six] == true[six]):.3f} (paper 0.711, n = {six.sum()})")
print(f"predicted 3+: {np.mean(pred >= 3):.1%} of incidents")
diff = saved.assign(ours=pred, ours_raw=raw)[pred != saved["prediction"].to_numpy()]
if len(diff):
    print(diff[["incident_number", "true_label", "prediction", "ours", "raw_output", "ours_raw"]].to_string(index=False))
