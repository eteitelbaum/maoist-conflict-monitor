"""Death counts from Flan-T5-Large fine-tuned on SATP armed assaults and bombings.

Matches code-satp/models/count-models (death-count-extraction-seq2seq.ipynb, the paper's
baseline S0): the same prompt, input cut at 512 tokens, greedy decoding up to 16 tokens,
and utils/extraction_utils.extract_number to read the answer (0 when no number is found).
Test set (859 incidents): MAE 0.156, 95.0% exact, 71% exact for 6 or more deaths.

The model was trained only on incidents whose first action was an armed assault or a
bombing; elsewhere deaths are rare (3% of other incidents, most of them kidnappings that
also list an assault). So the server runs it only when the action-type model finds an
armed assault or a bombing, and otherwise reports 0 deaths.

Environment variables:
    SATP_DEATHS_MODEL  Hub repo or local folder (default gw-code-satp/satp-flan-t5-large-deaths)
"""

import os
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_SOURCE = "gw-code-satp/satp-flan-t5-large-deaths"
PROMPT = "How many people were killed? Answer with only a number.\n\n{}"
IN_SCOPE = {"armed_assault", "bombing"}
CHECK_AT = 3  # counts this high go to an LLM check (to come); T5 is weakest there
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def extract_number(text):
    """The notebook's parser: an integer, else the first digits, else a number word; None if none."""
    text = str(text).strip().rstrip(".")
    if not text:
        return None
    try:
        return max(0, int(text))
    except ValueError:
        pass
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())
    for word, num in WORDS.items():
        if word in text.lower():
            return num
    return None


class DeathCounter:
    def __init__(self, source=None):
        self.source = source or os.environ.get("SATP_DEATHS_MODEL", DEFAULT_SOURCE)
        self.tokenizer = AutoTokenizer.from_pretrained(self.source)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.source).eval()

    @torch.inference_mode()
    def generate(self, texts, batch_size=16):
        """Raw model output for each report."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer([PROMPT.format(t) for t in texts[i:i + batch_size]],
                                   truncation=True, max_length=512, padding=True, return_tensors="pt")
            ids = self.model.generate(**batch, max_length=16, num_beams=1, do_sample=False)
            out += self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return out

    def count(self, texts):
        """(deaths, raw output, parsed) for each report; deaths is 0 when no number is found."""
        results = []
        for raw in self.generate(texts):
            n = extract_number(raw)
            results.append((n if n is not None else 0, raw, n is not None))
        return results
