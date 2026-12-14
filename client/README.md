# Client

Dash app. For now, one view: a district map of the 9,921 hand-coded incidents, 2005–2016. Still to come: the live tab (paste a report, see the server's coding and how sure it is), model-coded incidents on the map, and views of how the models did.

## Run

From the repository root:

```bash
pip install -r client/requirements.txt
python client/app.py                 # http://127.0.0.1:8050
```

On a host: `gunicorn --chdir client app:server`.

## Map

- **Filters:** state (the map flies to it), years, action taker (Maoists, security forces, unknown); count incidents or deaths, as a total or per 100,000 people per year (2011 Census). Deaths are as coded: all sides, including attackers claimed killed; not injuries.
- **Colors:** quantile classes of the districts with at least one incident (ColorBrewer OrRd); grey for none. For a single year, the classes come from every year pooled, so a color means the same number in each year.
- **Play** steps through the years one at a time.
- **Hover** a district for its name, state, incidents and deaths (totals and rates) and population.

The district shapes load once from `assets/`. A filter change sends only each district's color, through the GeoJSON layer's `hideout`, and `assets/map.js` restyles the shapes already in the browser, so the map neither reloads nor flashes.

## Files

| File | Purpose |
|---|---|
| `app.py` | layout and callbacks |
| `mapdata.py` | data loading, filters, class breaks and colors (no Dash code) |
| `assets/map.js` | style functions that read `hideout` |
| `assets/app.css` | layout |
| `data/README.md` | data sources and licenses |
