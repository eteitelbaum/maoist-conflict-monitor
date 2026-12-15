"""Load the three SATP classifiers from the Hugging Face Hub and apply each one's decision rule.

Models (ConfliBERT fine-tuned on SATP incident summaries, 2005-2016; trained by
code-satp/models/classification-models/train_production.py):
    perpetrator  one label:  softmax, the most likely of Security, Maoist, Unknown
    action-type  any labels: sigmoid(logit / T) > threshold        (T = 1, threshold 0.5)
    target-type  any labels: sigmoid(logit / T) >= threshold       (T = 1.15, threshold 0.40)
Each model's inference_config.json on the Hub holds its labels, threshold, temperature,
input length and test scores; this file reads them rather than repeating them.

Low-confidence flags (checked on each model's test set; see flag_stats.json):
    perpetrator  the top probability is below 0.8
    multi-label  some label's probability is within 0.2 of the threshold, or no label passes it

Environment variables:
    SATP_MODEL_DIR       load from this folder (one subfolder per repo name) instead of the Hub
    SATP_MODEL_REVISION  Hub revision (branch, tag or commit) to load; default "main"
"""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HUB_USER = "gw-code-satp"
TASKS = {  # task name in the API -> Hub repo
    "perpetrator": "satp-conflibert-perpetrator",
    "action_type": "satp-conflibert-action-type",
    "target_type": "satp-conflibert-target-type",
}
PERPETRATOR_FLAG = 0.8   # flag when the top probability is below this
MARGIN_FLAG = 0.2        # flag when a label's probability is this close to its threshold


class Classifier:
    """One fine-tuned model plus its decision rule."""

    def __init__(self, task, repo):
        self.task = task
        local = os.environ.get("SATP_MODEL_DIR")
        if local:
            source = str(Path(local) / repo)
            config_path = Path(source) / "inference_config.json"
            kwargs = {}
        else:
            source = f"{HUB_USER}/{repo}"
            revision = os.environ.get("SATP_MODEL_REVISION", "main")
            config_path = hf_hub_download(source, "inference_config.json", revision=revision)
            kwargs = {"revision": revision}
        self.source = source
        self.config = json.loads(Path(config_path).read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs).eval()
        self.labels = self.config["labels"]
        self.max_length = self.config["max_length"]
        self.multi_label = self.config["problem_type"] == "multi_label_classification"
        self.temperature = self.config.get("temperature", 1.0)
        self.threshold = self.config.get("threshold")
        # the training script used > for action type and >= for target type; keep each as trained
        self.inclusive = ">=" in self.config["decision"]

    @torch.inference_mode()
    def predict(self, texts):
        batch = self.tokenizer(texts, truncation=True, max_length=self.max_length,
                               padding=True, return_tensors="pt")
        logits = self.model(**batch).logits.float()
        if self.multi_label:
            probs = torch.sigmoid(logits / self.temperature).numpy()
            return [self._multi(p) for p in probs]
        probs = torch.softmax(logits, dim=-1).numpy()
        return [self._single(p) for p in probs]

    def _single(self, p):
        i = int(p.argmax())
        return {
            "label": self.labels[i],
            "probabilities": {lab: round(float(x), 4) for lab, x in zip(self.labels, p)},
            "low_confidence": bool(p[i] < PERPETRATOR_FLAG),
        }

    def _multi(self, p):
        passed = p >= self.threshold if self.inclusive else p > self.threshold
        chosen = [lab for lab, keep in zip(self.labels, passed) if keep]
        close = [lab for lab, x in zip(self.labels, p) if abs(x - self.threshold) < MARGIN_FLAG]
        return {
            "labels": chosen,
            "probabilities": {lab: round(float(x), 4) for lab, x in zip(self.labels, p)},
            "close_calls": close,
            "low_confidence": bool(close) or not chosen,
        }

    def info(self):
        c = self.config
        return {
            "source": self.source,
            "base_model": c["base_model"],
            "labels": self.labels,
            "decision": c["decision"],
            "threshold": self.threshold,
            "temperature": self.temperature if self.multi_label else None,
            "strategy": c.get("strategy", "baseline"),
            "max_length_tokens": self.max_length,
            "epochs": c["epochs"],
            "split_sizes": c["split_sizes"],
            "test_metrics": c["test_metrics"],
            "paper_test_metrics": c["paper_test_metrics"],
            "test_f1_by_label": {lab: round(c["test_per_label"][lab]["f1-score"], 4)
                                 for lab in self.labels},
            "test_support_by_label": {lab: int(c["test_per_label"][lab]["support"])
                                      for lab in self.labels},
            "low_confidence_rule": (f"top probability below {PERPETRATOR_FLAG}" if not self.multi_label
                                    else f"a label's probability within {MARGIN_FLAG} of the "
                                         f"threshold, or no label passes it"),
        }


def load_all():
    return {task: Classifier(task, repo) for task, repo in TASKS.items()}
