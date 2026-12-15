# Server

FastAPI service that codes incident reports from India's Maoist insurgency. Three ConfliBERT classifiers and a Flan-T5-Large death-count model, fine-tuned on South Asia Terrorism Portal (SATP) summaries from 2005–2016, download from the Hugging Face Hub the first time the server starts (about 4.4 GB, cached afterwards) and load once. The server needs about 5 GB of memory.

| Task | Model on the Hub | Decision | Test score (paper) |
|---|---|---|---|
| Perpetrator (Security, Maoist, Unknown) | [satp-conflibert-perpetrator](https://huggingface.co/gw-code-satp/satp-conflibert-perpetrator) | most likely label | weighted F1 0.948 (0.951) |
| Action type (7 labels, any number) | [satp-conflibert-action-type](https://huggingface.co/gw-code-satp/satp-conflibert-action-type) | probability > 0.5 | micro F1 0.941 (0.942) |
| Target type (9 labels, any number) | [satp-conflibert-target-type](https://huggingface.co/gw-code-satp/satp-conflibert-target-type) | calibrated probability ≥ 0.40 | micro F1 0.853 (0.859) |
| Deaths |  [satp-flan-t5-large-deaths](https://huggingface.co/gw-code-satp/satp-flan-t5-large-deaths) | the number in Flan-T5's answer | MAE 0.156, 95.0% exact (same) |
| Incident filter (is the report an incident?) | [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) via Hugging Face Inference Providers | the codebook's definition of an incident (`llm_relevance.py`) | 2006–2016 entries: 299 of 300 coded and 44 of 300 uncoded called incidents |
| Deaths, 3 or more | [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) via Hugging Face Inference Providers | the paper's few-shot prompt (L4) | with Flan-T5: MAE 0.104, 95.9% exact |

**Deaths.** Flan-T5 was trained on armed assaults and bombings only, so it runs when the action-type model finds one of those; other reports get 0 deaths with `estimated: false` (only 3% of other incidents have deaths, mostly kidnappings that also list an assault). Flan-T5 is least accurate for large counts (71% exact at 6+), so when it counts 3 or more (13% of test incidents), Llama-3.3-70B counts again with the paper's prompt (instruction and nine examples) and its count is used: 84% exact at 6+, MAE 0.079 on the validation set against 0.248 for Flan-T5 alone. The response gives both counts, `source` and `llm_status`. `check` is true when the two disagree (13% of the reports sent; Llama was right in 10 of 15 on the test set, Flan-T5 in 2) or when Llama could not be asked: no `HF_TOKEN`, the day's limit reached, no credit left (`out_of_credit`) or any other error. Then Flan-T5's count is used. Calls go one at a time, and after a failure the rest of that request skips Llama.

**Incident filter.** The classifiers were trained only on incidents, so they code anything. SATP's timeline also carries statements, statistics, policy news, court cases, threats, bandh calls and posters, which the coders skipped. A separate step asks Llama-3.3-70B whether each report is an incident under the codebook (a specific event in which at least one of the seven actions happened) and, if not, what kind of report it is. It doesn't gate the other steps: every report is coded either way, and `incident` says whether the map counts it. When Llama can't be asked, `incident` falls back to the action rule (at least one action passes), and `relevance.source` says which was used. Tested with `check_relevance.py` on 600 SATP entries from 2006–2016: Llama called 299 of 300 entries that match a coded incident incidents and 44 of 300 that match none (the action rule: 300 and 93), and some of those 44 look like incidents the coders missed. A fine-tuned classifier is meant to replace it (satp-data issue #7).

**Cost.** About 600 tokens a call, so roughly $0.06 per 1,000 calls at DeepInfra's price. The incident filter adds about 850 tokens for every report. `SATP_LLM_DAILY_LIMIT` caps calls per day for both steps together (default 500); the day's count is kept in `server/llm_usage.json`. For a public deployment use a fine-grained token that can only call Inference Providers, prepaid credit with auto-recharge off, and set it as a host secret.

## Endpoints

- `GET /health`: `{"status": "ok", "models": [...], "llm": true}` once the models are loaded (`llm`: whether the LLM step is on)
- `GET /model-info`: for each model, its source, decision rule, test scores (ours and the paper's), F1 for each label, and how the low-confidence flag did on the test set; for deaths, the LLM step's scores and today's call count
- `POST /classify`: send `{"reports": ["...", ...]}` (1–50 reports, each 20–10,000 characters); get back one coding per report, in order, with every label's probability. Anything else gets a 422 with the reason

**Low confidence.** A report is flagged when the perpetrator's top probability is below 0.8, or when an action or target label's probability is within 0.2 of its threshold (`close_calls`), or when no label passes. On the test sets the flag marks 4% of incidents for perpetrator, 8% for action type and 19% for target type, and catches 47%, 37% and 57% of the misses; flagged incidents were right 38–48% of the time, unflagged ones 89–97% (`flag_stats.json`; the cutoffs were chosen on these test sets).

## Run

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r server/requirements-dev.txt
uvicorn main:app --app-dir server        # docs at http://127.0.0.1:8000/docs
pytest server/tests                      # 26 tests; a fake LLM, no calls
```

`SATP_MODEL_DIR` loads the classifiers from a local folder instead of the Hub, `SATP_MODEL_REVISION` pins a Hub revision, and `SATP_DEATHS_MODEL` names another deaths model (Hub repo or folder). `HF_TOKEN` turns on the LLM step; `SATP_LLM_MODEL`, `SATP_LLM_PROVIDER`, `SATP_LLM_DAILY_LIMIT` and `SATP_LLM_USAGE_FILE` change it (see `llm_deaths.py`).

## Deploy on Modal

`modal_app.py` runs the same app on [Modal](https://modal.com), which builds the container itself (no Dockerfile). Once:

1. Create a Modal account, then `pip install modal` and `modal setup` (signs in through the browser).
2. In the Modal dashboard, add a secret named `satp-hf` with one key, `HF_TOKEN`: a fine-grained Hugging Face token that can only call Inference Providers.

Then, from the repository root:

```bash
modal deploy server/modal_app.py         # prints the server's URL
```

The models are built into the image, so a cold start loads them from disk. The server stops after 5 minutes without a request and costs nothing while stopped; the first request after that waits for it to start (expect under a minute). One container at most, 2 CPUs and 8 GB of memory. The day's LLM call count is kept on a Modal Volume (`satp-llm-usage`), so the daily limit holds across restarts. The client finds the server through `SERVER_URL`.

## Checks that need the SATP data (not in this repository)

- `check_test_set.py`: sends test incidents through `/classify` and compares them with the training run's saved predictions. On 200 per task: identical labels, probabilities within 0.0001
- `check_deaths.py`: runs the deaths model on its 859 test incidents and compares with the paper run's saved outputs: all identical (MAE 0.156)
- `make_flag_stats.py`: scores the low-confidence flags on the test sets and writes `flag_stats.json`
- `check_relevance.py`: tests the incident filter, and the action rule, on 2006–2016 SATP entries that match a coded incident or none (text and answers cached outside the repository)
- `check_llm_deaths.py`: runs an LLM on the 859 validation and test incidents (answers cached outside the repository) and compares with the paper's Llama-3.1-8B. `--provider openai` runs an OpenAI model for comparison
