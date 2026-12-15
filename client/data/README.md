# Client data

| File | Contents | Source and license |
|---|---|---|
| `satp_incidents.csv` | One row per hand-coded incident (9,921; 2005–2016): every coded column except the two free-text ones (the summary and the coders' description of property damage), plus 2011 district IDs (`pc11_state_id`, `pc11_district_id`; 99 incidents unmatched) | SATP coded data (Teitelbaum, Shaik and Sharma 2026), CC BY 4.0. Built for the DATS 6401 midterm (`midterm/prep_data.py` in the course repository) from `code-satp` and its district crosswalk |
| `model_coded_2017_2026.csv` | One row per scraped SATP entry, 2017–2026, placed in one 2011 district (7,483 of 8,530): date, 2011 state and district IDs, how the district was found, and the server's coding (perpetrator, action and target labels as 0/1 columns with the hand-coded file's names, deaths with their source, the low-confidence flags) and the incident filter: `incident` (1 or 0, what the map uses), `incident_source` (`llm`, or `action_rule` where Llama gave no answer), `incident_kind` (Llama's kind: incident, statement, statistics, policy and so on) and `action_incident` (1 when the action model found at least one action). The map shows only `incident` = 1. No text | Coded by the app's server with `batch/code_entries.py` on December 14, 2026, from entries scraped by `scraping/scrape_satp.py` in `satp-data`; districts from `batch/match_districts.py` |
| `new_report_views.json` | For the Model performance tab: the share of reports at each confidence level on the test sets and on the 2017–2026 reports the incident filter calls incidents, with the share flagged; the incident filter's check on 2006–2016 reports and the kinds of 2017–2026 reports it leaves out. Totals only, no report text | Written by `client/make_new_report_views.py` from the saved test predictions, the batch's cached results and `server/check_relevance.py`'s results (all outside the repository) |
| `examples.json` | Seven SATP reports for the live tab, each with its coded perpetrator, first action, first target and deaths; all from held-out test sets | Text: South Asia Terrorism Portal (https://www.satp.org), quoted as short examples for a course demonstration. Labels: SATP coded data, CC BY 4.0 |
| `model_views.json` | Test-set scores for the Model performance tab: the served models' totals (per-label counts, confusion matrix, accuracy by confidence, death counts by hand-coded and predicted value) and the papers' model comparisons. Totals only, no report text | Written by `client/make_model_views.py` from the saved test predictions (`satp-production-models`) and the result tables in `code-satp/papers/`; every number is checked against the model READMEs, `server/flag_stats.json` and the papers |
| `../assets/districts_2011.geojson` | 641 simplified 2011 Census districts with population | SHRUG 2.2, CC BY-NC-SA 4.0 |
| `../assets/states_2011.geojson` | 35 simplified 2011 states | SHRUG 2.2, CC BY-NC-SA 4.0 |

The boundaries sit in `assets/` so the browser loads them once, as static files.

**SATP text.** The incident summaries come from the South Asia Terrorism Portal and are covered by its terms of use (https://www.satp.org/disclaimer), so the data files store no SATP text. The one exception is `examples.json`: seven reports quoted, with the source named, as examples for the live tab.

**SHRUG.** The boundaries and population are derived from SHRUG and carry its license (attribution, non-commercial, share-alike), not the repository's MIT license, which covers the code. Cite:

- Asher, Sam, Tobias Lunt, Ryu Matsuura, and Paul Novosad. 2021. "Development Research at High Geographic Resolution: An Analysis of Night-Lights, Firms, and Poverty in India Using the SHRUG Open Data Platform." *World Bank Economic Review* 35(4).
- Office of the Registrar General and Census Commissioner, India. 2011. Census of India. Accessed via SHRUG v2.2, December 2, 2026.

Simplification moves borders by up to about 2 km: fine for drawing, not for spatial joins.
