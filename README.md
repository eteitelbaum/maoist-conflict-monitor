# Maoist Conflict Monitor

An app that maps India's Maoist insurgency and codes reports of it with machine learning. A Dash client shows the map and the models' test scores, and sends any pasted report to a FastAPI server, where fine-tuned language models say who acted, what they did, against whom, and how many died, each with a measure of how sure the model is.

The data are reports from the South Asia Terrorism Portal (SATP). The 9,921 incidents of 2005–2016 were coded by hand. The 8,529 reports of 2017–2026 were scraped and coded by the app's own models, with an LLM filter deciding which ones are incidents.

## Where it runs

- **App:** https://eteitelbaum-maoist-conflict-monitor.share.connect.posit.cloud/ (Posit Connect Cloud)
- **Coding server:** https://eteitelbaum--maoist-conflict-monitor.us-east.modal.run (Modal; API docs at `/docs`). It stops after 5 minutes without a request, so the first report after a pause waits for it to start.

## What the app does

- **Map of Incidents.** Districts colored by incidents or deaths, as totals or per 100,000 people, for any range of years from 2005 to 2026 (hand-coded to 2016, model-coded from 2017), by state, actor, action and target. Play steps through the years. Two layers start off. **Points** places incidents at the village or town the report names (only sure matches), with the place on hover and the coded event on click. **Clusters** draws DBSCAN clusters of those points.
- **Model Performance.** Test-set scores of the served models next to the paper's comparison models, how sure the models are on new reports compared with the test sets and how often they are right when unsure, how the incident filter was checked, and how well incidents are placed at villages and towns.
- **Code a Report.** Paste a report, or pick one of seven examples, and the server codes it. Each answer shows the probabilities, the decision thresholds, a low-confidence flag, the death count and which model gave it, and whether the incident filter calls the report an incident.
- **About.** Data, models, scores, the map's methods and credits.

## How it works

| Step | Model or method | Where |
|---|---|---|
| Who acted, what they did, whom they targeted | Three fine-tuned ConfliBERT classifiers | Server |
| Deaths | Fine-tuned Flan-T5-Large, with Llama-3.3-70B counting again when Flan-T5 counts 3 or more | Server |
| Is it an incident? | Llama-3.3-70B with the codebook's definition (fallback, at least one action found) | Server |
| Which district | SATP's district tags matched to 2011 Census districts | Batch (`batch/match_districts.py`) |
| Which village or town | GPT-4o-mini and fuzzy matching to the 2011 Census and OpenStreetMap ([satp-geocoding](https://github.com/gw-code-satp/satp-geocoding)) | Batch (`batch/geocode_entries.py`) |

The classifiers are trained in [satp-classification](https://github.com/gw-code-satp/satp-classification) and the deaths model in [satp-death-counts](https://github.com/gw-code-satp/satp-death-counts). The server downloads all four from the [Hugging Face Hub](https://huggingface.co/gw-code-satp). Llama runs through Hugging Face Inference Providers. The batch scripts coded and placed the 2017–2026 reports once, and the app reads their results from `client/data/`. It stores no report text except the seven examples.

## What is in this repository

- `server/` FastAPI service that serves the models, its tests and the Modal deployment (`modal_app.py`). See [server/README.md](server/README.md).
- `client/` Dash app and the data files it reads. See [client/README.md](client/README.md) and [client/data/README.md](client/data/README.md).
- `batch/` scripts that coded, placed and geocoded the 2017–2026 reports. They need the scraped text and API keys, which are not in the repository.

## How to run it locally

Python 3.12. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r server/requirements-dev.txt -r client/requirements.txt

uvicorn main:app --app-dir server          # terminal 1: the server, http://127.0.0.1:8000/docs
python client/app.py                       # terminal 2: the app, http://127.0.0.1:8050
pytest server/tests                        # 26 tests, with a fake LLM
```

The first server start downloads the four models (about 4 GB). Without `HF_TOKEN` the server runs with no LLM steps: the incident filter falls back to the action rule and deaths are Flan-T5's alone. To use the deployed server instead of a local one, start the client with `SERVER_URL=https://eteitelbaum--maoist-conflict-monitor.us-east.modal.run`. The map and Model Performance tabs need no server.

To deploy the server on Modal, see [server/README.md](server/README.md). On a host such as Posit Connect Cloud or Render, the client runs with `gunicorn --chdir client app:server` and `SERVER_URL` set to the server.

## Limits

- The models were trained on the coders' short summaries of 2005–2016 incidents, while the 2017–2026 reports are SATP's full text, which is longer. The actor model is less sure of the new reports (it flags 6.5% of them as low confidence, against 4.3% of test reports); the action and target models flag about as many as on the test sets.
- Model-coded counts are close to but not the same as hand-coded ones. A report can describe more than one incident, and the incident filter makes its own mistakes (in a 2006–2016 test it kept 299 of 300 coded reports and 44 of 300 uncoded ones).
- Model-coded deaths are counted only in armed assaults and bombings.
- About 4 in 10 incidents have no point on the map, because the report names nothing below the district or the match is not sure. The points are preliminary: their check used the same 100 incidents the matching rules were tuned on.
- The deployed server takes a while to start after it has been idle.

## AI use

The app's code and documentation were written with Claude Code (Anthropic), directed and reviewed by the author. The analysis it rests on (the coded data, the models and their evaluation) comes from the papers and repositories credited below. Inside the app, Llama-3.3-70B filters reports and recounts deaths, and GPT-4o-mini read the reports to find the places they name.

## Credits

- Incident reports from the [South Asia Terrorism Portal](https://www.satp.org).
- The coded data and the actor, action and target models come from Teitelbaum, Shaik and Sharma (2026), ["The Limits and Promise of Automated Event Coding: Evidence from the South Asia Terrorism Portal"](https://dx.doi.org/10.2139/ssrn.6163986), SSRN Working Paper. The coded data are released under CC BY 4.0.
- The death-count model and its evaluation come from Teitelbaum (2026), ["From Narratives to Numbers: Evaluating Automated Fatality Count Extraction for Conflict Event Data"](https://github.com/gw-code-satp/satp-death-counts), working paper presented at the APSA Virtual Research Meeting, April 2026.
- District boundaries, population, villages and towns from SHRUG 2.2 (Asher, Lunt, Matsuura and Novosad 2021), CC BY-NC-SA 4.0. Some place points from OpenStreetMap contributors (ODbL). Map tiles by Esri.
- Builds on the SATP coding project ([code-satp](https://github.com/gw-code-satp/code-satp), now split into the [gw-code-satp](https://github.com/gw-code-satp) repositories), including the earlier inference apps built by the project's student research assistants.
- Final project for DATS 6401, Visualization of Complex Data, George Washington University.

Code under the MIT License (see `LICENSE`).
