# Server

FastAPI service that codes incident reports from India's Maoist insurgency. Three ConfliBERT models, fine-tuned on South Asia Terrorism Portal (SATP) summaries from 2005–2016, download from the Hugging Face Hub the first time the server starts (about 1.3 GB, cached afterwards) and load once.

| Task | Model on the Hub | Decision | Test score (paper) |
|---|---|---|---|
| Perpetrator (Security, Maoist, Unknown) | [satp-conflibert-perpetrator](https://huggingface.co/eteitelbaum/satp-conflibert-perpetrator) | most likely label | weighted F1 0.948 (0.951) |
| Action type (7 labels, any number) | [satp-conflibert-action-type](https://huggingface.co/eteitelbaum/satp-conflibert-action-type) | probability > 0.5 | micro F1 0.941 (0.942) |
| Target type (9 labels, any number) | [satp-conflibert-target-type](https://huggingface.co/eteitelbaum/satp-conflibert-target-type) | calibrated probability ≥ 0.40 | micro F1 0.853 (0.859) |

Deaths (Flan-T5, with an LLM check at 3 or more) are to come; `deaths` is `null` for now.

## Endpoints

- `GET /health`: `{"status": "ok", "models": [...]}` once the models are loaded
- `GET /model-info`: for each model, its source, decision rule, test scores (ours and the paper's), F1 for each label, and how the low-confidence flag did on the test set
- `POST /classify`: send `{"reports": ["...", ...]}` (1–50 reports, each 20–10,000 characters); get back one coding per report, in order, with every label's probability. Anything else gets a 422 with the reason

**Low confidence.** A report is flagged when the perpetrator's top probability is below 0.8, or when an action or target label's probability is within 0.2 of its threshold (`close_calls`), or when no label passes. On the test sets the flag marks 4% of incidents for perpetrator, 8% for action type and 19% for target type, and catches 47%, 37% and 57% of the misses; flagged incidents were right 38–48% of the time, unflagged ones 89–97% (`flag_stats.json`; the cutoffs were chosen on these test sets).

## Run

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r server/requirements-dev.txt
uvicorn main:app --app-dir server        # docs at http://127.0.0.1:8000/docs
pytest server/tests                      # 15 tests
```

`SATP_MODEL_DIR` loads the models from a local folder instead of the Hub, and `SATP_MODEL_REVISION` pins a Hub revision.

## Checks that need the SATP data (not in this repository)

- `check_test_set.py`: sends test incidents through `/classify` and compares them with the training run's saved predictions. On 200 per task: identical labels, probabilities within 0.0001
- `make_flag_stats.py`: scores the low-confidence flags on the test sets and writes `flag_stats.json`
