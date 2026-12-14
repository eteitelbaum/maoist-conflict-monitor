"""Second opinion on large death counts: Llama-3.3-70B-Instruct with the paper's L4 prompt.

Flan-T5 is least accurate for large counts, but rarely mistakes a large count for a
small one, so reports where it says 3 or more go to an LLM. On the validation set a
cutoff of 3 keeps all of the gain while sending 13% of reports (2 or 1 gain at most
0.007 MAE). With Llama-3.3-70B this way: validation MAE 0.079 (T5 alone 0.248), test
MAE 0.104, 84.2% exact at 6+ (T5 alone 71.1%). When the two disagree (13-18% of the
reports sent), Llama is right about 70% of the time; when they agree, 93-97%.

The prompt is code-satp's make_input_l4 (models/count-models/utils/llm_utils.py), copied
exactly, sent as chat turns: the instruction as a system message and the nine examples
as earlier user/assistant turns. parse_fatalities is the paper's parser. The paper's
Llama-3.1-8B needs the prompt as raw text, which the Hugging Face router doesn't offer;
through chat it does worse (validation MAE 0.093-0.290 vs 0.084), while the 70B in chat
matches it (0.079). Chosen over GPT-4o-mini (0.079 / 0.093) as cheaper, open-weight and
on the same platform as the other models.

Environment variables:
    HF_TOKEN               Hugging Face token with inference permission (none: no LLM step)
    SATP_LLM_PROVIDER      Hugging Face inference provider (default deepinfra)
    SATP_LLM_MODEL         model (default meta-llama/Llama-3.3-70B-Instruct)
    SATP_LLM_STYLE         chat (default) or text (the whole prompt as one message)
    SATP_LLM_DAILY_LIMIT   most LLM calls per day, UTC (default 500)
    SATP_LLM_USAGE_FILE    where the day's count is kept (default server/llm_usage.json)
"""

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

L4_PREFIX = 'How many people were killed? Answer with only a number. Return JSON exactly as: {"fatalities": <integer>}. If no fatalities are mentioned, use 0. Count all reported deaths on all sides, including claimed attacker casualties even if bodies were not recovered.\n\nText: Seven CRPF personnel were injured in a landmine blast in the Bijapur District.\nAnswer: {"fatalities": 0}\n\nText: CPI-Maoists killed one villager in Garwah district\nAnswer: {"fatalities": 1}\n\nText: CPI-Maoist cadres kill two farmers in the Rohtas District.\nAnswer: {"fatalities": 2}\n\nText: Three persons were killed and five others injured by the CPI-Maoist at Khaira village in Lakhisarai District.\nAnswer: {"fatalities": 3}\n\nText: Seven CPI-Maoist cadres were killed in a gun battle with SFs in Latehar District.\nAnswer: {"fatalities": 7}\n\nText: Three Maoists and a civilian were killed during an encounter at Bhejji locality in the Dantewada District.\nAnswer: {"fatalities": 4}\n\nText: Police claimed to have killed six cadres of the CPI-Maoist in an encounter at Bangudwa Naktaia hills in the Gaya District. The Deputy Superintendent of Police said that dead bodies of the slain Maoists could not be recovered from the encounter site as these were taken away by their colleagues.\nAnswer: {"fatalities": 6}\n\nText: Three troopers of CoBRA were killed and at least 15 others were injured in an encounter with CPI-Maoist cadres in Sukma District. Officials said while two Commandos had succumbed to bullet injuries on March 3, their colleague died on March 4. At least 15 others were injured.\nAnswer: {"fatalities": 3}\n\nText: Five security personnel, including two STF troopers, were injured when CPI-Maoist cadres ambushed a team of SFs in Sukma District. Police also claimed to have gunned down at least 15 Maoists in the encounter although no bodies were recovered from the spot.\nAnswer: {"fatalities": 15}\n\nText: '
DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
DEFAULT_PROVIDER = "deepinfra"
DEFAULT_DAILY_LIMIT = 500


def make_prompt(text):
    return f"{L4_PREFIX}{text}\nAnswer:"


def make_messages(text, style="text"):
    """style "text": the L4 prompt as one message, as the paper sent it. style "chat": the
    instruction as a system message and the nine examples as earlier turns of the conversation."""
    if style == "text":
        return [{"role": "user", "content": make_prompt(text)}]
    instruction, *shots = L4_PREFIX.rstrip().split("\n\nText: ")
    messages = [{"role": "system", "content": instruction}]
    for shot in shots:
        if "\nAnswer: " in shot:
            example, answer = shot.split("\nAnswer: ")
            messages += [{"role": "user", "content": f"Text: {example}"},
                         {"role": "assistant", "content": answer}]
    return messages + [{"role": "user", "content": f"Text: {text}"}]


def parse_fatalities(s):
    """The paper's parser: the "fatalities" value if present, else the first count from 0 to 200, else 0."""
    if not s:
        return 0
    s = str(s).strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.IGNORECASE)
    if fenced:
        s = fenced.group(1).strip()
    s = s.replace("`", "")
    m = re.search(r'"fatalities"\s*:\s*(-?\d+)', s)
    if m:
        return max(0, int(m.group(1)))
    nums = [int(x) for x in re.findall(r"\d+", s)]
    if not nums:
        return 0
    plausible = [n for n in nums if 0 <= n <= 200]
    return plausible[0] if plausible else max(0, nums[0])


class DailyLimit:
    """Caps LLM calls per day (UTC). The count is kept in a small file so a restart the same
    day doesn't reset it (on a host without persistent disk a rebuild still does; the
    prepaid credit is the hard ceiling)."""

    def __init__(self, limit=None, path=None):
        self.limit = int(limit if limit is not None else os.environ.get("SATP_LLM_DAILY_LIMIT", DEFAULT_DAILY_LIMIT))
        self.path = Path(path or os.environ.get("SATP_LLM_USAGE_FILE", Path(__file__).with_name("llm_usage.json")))
        self.lock = threading.Lock()
        try:
            saved = json.loads(self.path.read_text())
            self.day, self.used = saved["day"], int(saved["used"])
        except (OSError, ValueError, KeyError):
            self.day, self.used = self.today(), 0

    @staticmethod
    def today():
        return datetime.now(timezone.utc).date().isoformat()

    def take(self):
        """Use one call; False when the day's limit is reached."""
        with self.lock:
            if self.day != self.today():
                self.day, self.used = self.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            try:
                self.path.write_text(json.dumps({"day": self.day, "used": self.used}))
            except OSError:
                pass  # keep counting in memory
            return True

    def status(self):
        with self.lock:
            used = self.used if self.day == self.today() else 0
            return {"limit": self.limit, "used_today": used}


class LLMCounter:
    """Calls the LLM through the Hugging Face router. Raises on any failure; the caller falls back to T5."""

    def __init__(self, token=None, style=None, model=None, provider=None, max_tokens=48):
        from huggingface_hub import InferenceClient
        self.style = style or os.environ.get("SATP_LLM_STYLE", "chat")
        self.model = model or os.environ.get("SATP_LLM_MODEL", DEFAULT_MODEL)
        self.provider = provider or os.environ.get("SATP_LLM_PROVIDER", DEFAULT_PROVIDER)
        self.max_tokens = max_tokens
        if self.provider == "openai":  # for comparison runs (e.g. gpt-4o-mini), not the app
            self.client = InferenceClient(base_url="https://api.openai.com/v1",
                                          api_key=os.environ["OPENAI_API_KEY"], timeout=60)
        else:
            self.client = InferenceClient(provider=self.provider, token=token or os.environ.get("HF_TOKEN"),
                                          timeout=60)

    def count(self, text):
        """(count, raw answer) for one report."""
        r = self.client.chat_completion(model=self.model, temperature=0, max_tokens=self.max_tokens,
                                        messages=make_messages(text, self.style))
        raw = r.choices[0].message.content or ""
        # models that reason first (Qwen 3 and later) put it in <think>...</think>; read the answer after it
        answer = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
        return parse_fatalities(answer), raw
