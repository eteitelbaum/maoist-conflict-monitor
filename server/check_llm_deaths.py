"""Run the LLM step (default Llama-3.3-70B, L4 prompt, Hugging Face router) on the death-count
validation and test sets, and compare with the paper's own Llama runs.

Needs files that hold SATP text, so not in this repository (folder layout as in
~/Documents/gw-code-satp/data/satp-production-models/deaths):
    paper-llm/llama3_8b_l4_{val,test}.csv   the paper's Llama outputs (with the report text)
    t5_val_predictions.csv, death_counts_flan-t5-large_predictions.csv   T5 on val and test
    python server/check_llm_deaths.py ~/Documents/gw-code-satp/data/satp-production-models/deaths
Answers are cached in <folder>/router-llm/, so a rerun only calls for missing reports.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from llm_deaths import LLMCounter

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path)
ap.add_argument("--n", type=int, default=0, help="first N reports per split (0 = all)")
ap.add_argument("--cutoff", type=int, default=3)
ap.add_argument("--style", choices=["text", "chat"], default="chat")
ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--model")
ap.add_argument("--provider")
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
D = args.folder.expanduser()
llm = LLMCounter(style=args.style, model=args.model, provider=args.provider, max_tokens=args.max_tokens)
cache_dir = D / "router-llm" / f"{llm.provider}-{llm.model.split('/')[-1]}" / args.style
cache_dir.mkdir(parents=True, exist_ok=True)

t5 = {
    "val": pd.read_csv(D / "t5_val_predictions.csv")[["incident_number", "t5"]],
    "test": pd.read_csv(D / "death_counts_flan-t5-large_predictions.csv")[["incident_number", "prediction"]]
            .rename(columns={"prediction": "t5"}),
}


def ask(item):
    key, text = item
    path = cache_dir / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(3):
        try:
            n, raw = llm.count(text)
            out = {"count": n, "raw": raw}
            path.write_text(json.dumps(out))
            return out
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
    return {"count": None, "raw": None, "error": err}


for split in args.splits:
    paper = pd.read_csv(D / "paper-llm" / f"llama3_8b_l4_{split}.csv")
    if args.n:
        paper = paper.head(args.n)
    keys = [f"{split}-{i}" for i in range(len(paper))]
    with ThreadPoolExecutor(args.threads) as pool:
        answers = list(pool.map(ask, zip(keys, paper["incident_summary"])))
    failed = sum(a["count"] is None for a in answers)
    m = paper.assign(router=[a["count"] for a in answers]).merge(t5[split], on="incident_number")
    m = m[m.router.notna()]
    y, a, ours, theirs = (m.total_fatalities.to_numpy(), m.t5.to_numpy(),
                          m.router.to_numpy().astype(int), m.prediction.to_numpy())
    six = y >= 6
    print(f"\n{split}: {len(m)} reports ({failed} failed calls)")
    print(f"  {llm.model} via {llm.provider} ({args.style}) vs the paper's Llama: same count {np.mean(ours == theirs):.1%}")
    for name, pred in [("paper's Llama alone", theirs), ("this model alone", ours),
                       (f"T5, paper's Llama at {args.cutoff}+", np.where(a >= args.cutoff, theirs, a)),
                       (f"T5, this model at {args.cutoff}+", np.where(a >= args.cutoff, ours, a))]:
        print(f"  {name:28s} MAE {np.abs(pred - y).mean():.3f}  exact {np.mean(pred == y):.3f}  "
              f"6+ exact {np.mean(pred[six] == y[six]):.3f}")
