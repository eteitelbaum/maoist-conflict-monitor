"""Check that the server reproduces the training run's test-set predictions.

Sends test incidents through POST /classify (in process, models from the Hub) and compares
labels and probabilities with test_predictions.csv from train_production.py. Needs the
SATP text (code-satp/data), which is not in this repository:
    python server/check_test_set.py ~/Documents/gw-code-satp/code-satp/data \
        ~/Documents/gw-code-satp/data/satp-production-models/classifiers --n 200
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from main import app

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path, help="code-satp/data")
ap.add_argument("predictions", type=Path, help="folder with <task>-2ep/test_predictions.csv")
ap.add_argument("--n", type=int, default=200, help="test incidents per task (0 = all)")
args = ap.parse_args()

TASKS = {"perpetrator": ("perpetrator.csv", "perpetrator-2ep"),
         "action_type": ("action_type.csv", "action-type-2ep"),
         "target_type": ("target_type.csv", "target-type-2ep")}

with TestClient(app) as client:
    for task, (data_file, folder) in TASKS.items():
        text = pd.read_csv(args.data.expanduser() / data_file)["incident_summary"]
        saved = pd.read_csv(args.predictions.expanduser() / folder / "test_predictions.csv")
        if args.n:
            saved = saved.sample(min(args.n, len(saved)), random_state=0)
        reports = text.loc[saved["row"]].str.strip().tolist()
        results = []
        for i in range(0, len(reports), 50):
            r = client.post("/classify", json={"reports": reports[i:i + 50]})
            r.raise_for_status()
            results += [x[task] for x in r.json()["results"]]
        labels = list(results[0]["probabilities"])
        ours = np.array([[x["probabilities"][lab] for lab in labels] for x in results])
        theirs = saved[[f"prob_{lab}" for lab in labels]].to_numpy()
        if task == "perpetrator":
            same = np.mean([x["label"] == t for x, t in zip(results, saved["pred"])])
        else:
            pred = saved[[f"pred_{lab}" for lab in labels]].to_numpy().astype(bool)
            mine = np.array([[lab in x["labels"] for lab in labels] for x in results])
            same = (pred == mine).all(axis=1).mean()
        print(f"{task}: {len(reports)} test incidents, same labels {same:.1%}, "
              f"largest probability difference {np.abs(ours - theirs).max():.4f}")
