"""Is this SATP entry an incident? Llama-3.3-70B-Instruct applies the codebook's definition.

The classifiers were trained only on incidents, so they code whatever they are given. SATP's
timeline also carries statements, statistics, policy news, court cases, threats, bandh calls,
posters and follow-ups, which the coders skipped (the codebook's "non-events"). This step asks
an LLM to apply the coders' rule: an incident is a specific event, reported as news, in which at
least one of the seven actions happened. Non-incidents also get a kind, for counting them.

It replaces the stopgap rule (incident = the action model finds at least one action) where the LLM
answers, and falls back to it where it cannot be asked. Being tested on 2006-2016 entries linked to
the coded data (check_relevance.py); a fine-tuned classifier is meant to replace it (satp-data #7).

Uses the same Hugging Face router, token, model and provider settings as llm_deaths.py.
"""

import json
import os
import re

from llm_deaths import DEFAULT_MODEL, DEFAULT_PROVIDER

KINDS = ("incident", "statistics", "statement", "policy", "operation", "court", "threat", "protest",
         "propaganda", "civic_action", "follow_up", "other")

PROMPT_VERSION = 2  # 1: first test, December 14, 2026

INSTRUCTIONS = """You screen reports from the South Asia Terrorism Portal (SATP) timeline of India's Maoist insurgency for a dataset of incidents.

An incident is a specific event, reported as news, in which at least one of these actions happened:
- armed assault: an attack, ambush, encounter or exchange of fire, or a killing or beating
- bombing: an explosion, such as an IED or landmine blast
- facility or infrastructure attack: damage to or destruction of buildings, vehicles, roads, railways, towers or other property
- hijacking or kidnapping: an abduction
- arrest: a security operation that led to one or more arrests
- surrender: one or more Maoists surrendering to the authorities
- seizure: a security operation that recovered weapons, explosives, cash or other goods, including a bomb found and defused

These count as incidents:
- an arrest of people for an earlier attack (the arrest is the new event)
- the first report of bodies found after a clash
- a report that describes several separate incidents
- Maoists killing someone they accuse of being a police informer
- an exchange of fire with no casualties

These are not incidents:
- statistics or totals over a period, such as the number killed, arrested or surrendered this year
- statements, claims, warnings and press releases, including Maoists claiming responsibility for an attack reported earlier
- policy, government plans, funding, deployments, meetings and visits
- reports that a security operation was launched or is going on, without a specific arrest, seizure or clash
- court cases, charge sheets, sentences and bail
- threats, extortion demands and threat letters
- strike or bandh calls, protests, rallies and calls to boycott elections
- posters, banners, leaflets, and Maoist outreach such as meetings with villagers or handing out goods
- state development, welfare or civic action programmes
- later reports about an event already reported, such as updates, investigations, funerals, compensation, releases of hostages, escapes, or prisoners moved or produced in court
- deaths or injuries not caused by people, such as animal attacks, accidents or illness

Answer with JSON only: {"incident": true or false, "kind": K}. K is "incident" for an incident. Otherwise K is one of "statistics", "statement", "policy", "operation", "court", "threat", "protest", "propaganda", "civic_action", "follow_up", "other"."""


def make_messages(text):
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": f"Report: {text}"}]


def parse(raw):
    """(incident, kind) from the answer; (None, None) when it can't be read."""
    s = re.sub(r"<think>[\s\S]*?</think>|```(?:json)?", "", raw or "").strip()
    m = re.search(r"\{[\s\S]*?\}", s)
    try:
        d = json.loads(m.group(0)) if m else {}
    except ValueError:
        d = {}
    incident = d.get("incident")
    if not isinstance(incident, bool):
        return None, None
    kind = d.get("kind") if d.get("kind") in KINDS else ("incident" if incident else "other")
    if incident != (kind == "incident"):  # the two parts disagree: trust the yes/no
        kind = "incident" if incident else "other"
    return incident, kind


class LLMRelevance:
    """Calls the LLM through the Hugging Face router. Raises on any failure; the caller falls back."""

    def __init__(self, token=None, model=None, provider=None, max_tokens=32):
        from huggingface_hub import InferenceClient
        self.model = model or os.environ.get("SATP_LLM_MODEL", DEFAULT_MODEL)
        self.provider = provider or os.environ.get("SATP_LLM_PROVIDER", DEFAULT_PROVIDER)
        self.max_tokens = max_tokens
        self.client = InferenceClient(provider=self.provider, token=token or os.environ.get("HF_TOKEN"),
                                      timeout=60)

    def judge(self, text):
        """(incident, kind, raw answer) for one report; incident is None when the answer can't be read."""
        r = self.client.chat_completion(model=self.model, temperature=0, max_tokens=self.max_tokens,
                                        messages=make_messages(text))
        raw = r.choices[0].message.content or ""
        return (*parse(raw), raw)
