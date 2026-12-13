# Maoist Conflict Monitor

*Under construction (December 2026).*

An app that codes reports of violence in India's Maoist insurgency and maps them. Paste an incident report and fine-tuned language models say who acted, what they did, against whom, and how many died, each with a measure of how sure the model is. A map and time series show 2005–2016 incidents from the South Asia Terrorism Portal (SATP), coded by hand and by the models.

## Where it runs

Locally from a fresh clone (instructions below, to come); a deployed address will be added here.

## What is in this repository

- `server/`: FastAPI service that serves the models
- `client/`: Dash app (map, time series, live coding of a pasted report)

The models are trained in the research repository [code-satp](https://github.com/eteitelbaum/code-satp) (`models/classification-models/train_production.py`) and downloaded from the Hugging Face Hub when the server starts.

## How to run it locally

To come.

## Limits

To come.

## AI use

To come.

## Credits

Builds on the SATP coding project ([code-satp](https://github.com/eteitelbaum/code-satp)), including the earlier inference apps built by the project's student research assistants (`hugging-face-hosting-inference/`, `streamlit-app/`).
