# Client

Dash app with four tabs: a district map of SATP incidents, 2005–2026 (hand-coded to 2016, model-coded from 2017), with incident points and DBSCAN clusters; the models' test scores, how sure they are on new reports and how well incidents are placed; a live tab that codes a report through the server; and an About tab.

## Run

From the repository root:

```bash
pip install -r client/requirements.txt
python client/app.py                 # http://127.0.0.1:8050
```

The live tab needs the server (see `server/README.md`). The client finds it at `SERVER_URL`, by default `http://127.0.0.1:8000`:

```bash
uvicorn main:app --app-dir server --port 8000          # in another terminal
SERVER_URL=https://<your-server> python client/app.py  # or point at a deployed one
```

On a host: `gunicorn --chdir client app:server`.

## Map

- **Filters:** state (the map flies to it), years (2005–2026; the band under the slider marks hand-coded and model-coded years), actor (Maoists, security forces, unknown), action and target; count incidents or deaths, as a total or per 100,000 people per year (2011 Census). Deaths are as coded: all sides, including attackers claimed killed; not injuries.
- **Colors:** quantile classes of the districts with at least one incident (ColorBrewer OrRd); grey for none. For a single year, the classes come from every year pooled, so a color means the same number in each year.
- **Play** steps through the years one at a time.
- **Hover** a district for its name, state, incidents and deaths (totals and rates) and population.
- **Show Points** (off at first): incidents placed at a village or town, sure matches only (`mapdata.py` says how), colored by actor. Hover for the place, click for the coded event. They sit in their own pane above the districts.
- **Show Clusters** (off at first): DBSCAN on the points shown (haversine, 5 incidents within 10 or 25 km), each drawn as its convex hull plus 2 km.

The district shapes load once from `assets/`. A filter change sends only each district's color, through the GeoJSON layer's `hideout`, and `assets/map.js` restyles the shapes already in the browser, so the map neither reloads nor flashes.

## Model Performance

- **Actor, Action, Target:** test-set scores next to the papers' other models, the learning curve, F1 by label, the confusion matrix, confidence on new reports against the test set, and how often the model is right at each confidence level.
- **Deaths:** error and exact match next to the paper's models, and accuracy by number of deaths.
- **Incident Filter:** its check on 2006–2016 reports and what it leaves out of 2017–2026.
- **Geocoding:** where incidents are placed, agreement with the coders' villages, and distance from 100 hand-located points.

The numbers come from three JSON files in `data/`, written by the `make_*_views.py` scripts from results kept outside the repository.

## Code a report

- Pick one of seven example reports, or edit one, or paste your own, and press **Code It**. The client sends the text to the server's `/classify` and draws the answer; it holds no models.
- **Who acted, what they did, whom it targeted:** one bar per label, highest on top. Blue bars and ✓: the labels the model picks. The dashed line is the decision threshold (0.50 for actions, 0.40 for targets, read from `/model-info`); for who acted, the model picks the most likely side, and the line marks 0.80, below which the pick is flagged. "(close call)": within 0.20 of the threshold.
- **Flags** pair an icon with words (✓ confident, ⚠ low confidence), so color is never the only cue.
- **Deaths:** the count, which model it came from, and a ⚠ check flag when Flan-T5 and Llama disagree or Llama could not be asked. Counted only when an armed assault or bombing is found.
- **Model vs. hand-coded:** for an unedited example, the SATP coders' labels next to the model's.
- While a report is coded, the tab says the server may take up to a minute to start. If the server is down, the tab says so instead of failing.

## Files

| File | Purpose |
|---|---|
| `app.py` | layout, tabs and map callbacks |
| `coder.py` | the "Code a report" tab: calls the server, draws the charts |
| `models_tab.py` | the Model Performance tab |
| `about_tab.py` | the About tab |
| `make_model_views.py`, `make_new_report_views.py`, `make_geocoding_views.py` | write the Model Performance tab's JSON files (need files outside the repository) |
| `mapdata.py` | data loading, filters, class breaks and colors (no Dash code) |
| `assets/map.js` | style functions that read `hideout` |
| `assets/app.css` | layout |
| `data/examples.json` | seven example reports for the live tab |
| `data/README.md` | data sources and licenses |
