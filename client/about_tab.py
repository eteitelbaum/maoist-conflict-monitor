"""The "About" tab: where the data come from, how the models were trained and what the scores mean."""

from dash import dcc, html

TEXT = """
## About This App

The Maoist Conflict Monitor maps incidents in India's Maoist insurgency. Users can explore these events
and conflict-related deaths across India's states and districts and over time, and filter them by actor,
action and target. Where the data allow, incidents also appear as points, with popups giving details of
each event. The 2005–2016 incidents were hand-coded by students at the George Washington University, and
the 2017–2026 incidents were coded by a machine-learning pipeline described below. The Model Performance
tab shows how well the pipeline's models do, and the Code a Report tab lets users test the pipeline on an
SATP or similar conflict report.

## Data

Every incident comes from the [South Asia Terrorism Portal](https://www.satp.org) (SATP), which
publishes short reports of incidents in its timeline of the Maoist insurgency. Coders read the
reports for 2005–2016 and coded 9,921 incidents, recording who acted, what they did, whom they
targeted and how many people died. These hand-coded incidents are on the map, and every model in
the app was trained and tested on them.

The model-coded data on the map are SATP's reports for 2017–2026, which no one has hand-coded.
We collected 8,529 reports and coded each one with the app's models. Coders skipped reports that
were not incidents, such as statements, statistics, posters and court news, but the classifiers have
no way to skip them. So an incident filter decides which reports the map counts. Llama-3.3-70B reads
each report with the codebook's definition of an incident, a specific event in which at least one of
the seven actions happened. We tested it on 600 reports from 2006–2016, half matching a hand-coded
incident and half matching none. It called 299 of the 300 coded reports incidents and 44 of the 300
others, and some of those 44 look like incidents the coders missed. When Llama can't be asked, a
report counts as an incident if the action model finds at least one action. A fine-tuned model is
planned to replace Llama. A report can describe more than one incident, so model-coded counts are
close to but not the same as hand-coded ones.

Deaths count everyone reported killed on all sides, including attackers claimed killed. Injuries
are not counted.

The app stores no report text. The seven examples on the Code a Report tab are quoted from SATP,
all from held-out test sets.

## Map

Incidents are placed in 2011 Census districts. 99 of the 9,921 hand-coded incidents could not be
matched to a district and are left off the map. A model-coded report is placed when it names a place
in exactly one 2011 district, which holds for 7,483 of the 8,529. Model-coded deaths are counted only
in armed assaults and bombings. Districts are colored in quantile classes, and a single year uses classes
pooled over all years so colors compare from year to year.

**Points.** The points layer places incidents at a village or town. GPT-4o-mini reads each report
and names the places in it and where the incident happened, and code matches those names to 2011
Census villages and towns in the incident's district, or to OpenStreetMap. For hand-coded incidents
it reads the coders' summary, and for model-coded ones the SATP report. The map shows only sure
matches, a close name match rather than a fallback guess, with a spelling score of at least 0.9 when
the names differ. That is 5,949 of 9,822 hand-coded incidents (61%) and 4,045 of 6,191 model-coded
ones (65%). The rest name no place below the district or match less surely, and stay only in the
district colors. Places given only as a forest, a park or a subdistrict are left off too, since
their point would be the center of a large area. Where the coders of a 2005–2016 incident recorded a
village, the place on the map has the same name 83% of the time (3,744 incidents), and 93% for
incidents placed in a village or town. On 100 incidents located by hand, the pipeline
picked a place for 84, and 81% of those were right. The sure matches were right 89% of the time and
within 5 km 92% of the time. These checks used the same incidents the rules were tuned on, so the
points are preliminary. The method is in
[satp-geocoding](https://github.com/gw-code-satp/satp-geocoding).

**Clusters.** The clusters layer runs DBSCAN on the points shown, with haversine distance. A cluster
needs at least 5 incidents within 10 or 25 km of each other, and its outline is the convex hull of
its points plus 2 km. Clusters show where reports name places we can match, as well as where
violence happened.

## Models

**Actor, action and target.** Three ConfliBERT models, each fine-tuned on the hand-coded
incidents. The incidents were split at random into training (80%), validation (10%) and test (10%)
sets. Each model trained for two epochs, and the better epoch was chosen on the validation set.

- Actor gives one label, Security forces, Maoists or Unknown.
- Action can give several labels. A label is assigned when its probability is above 0.50.
- Target can give several labels. Reports with rare targets were drawn more often in training, and
  the probabilities were calibrated on the validation set. A label is assigned when its probability
  is 0.40 or more.

**Deaths.** A fine-tuned Flan-T5-Large model counts deaths in reports of armed assaults and
bombings, the incidents it was trained on (split 60/20/20 into training, validation and test sets).
It is least accurate for large counts, so when it counts 3 or more, Llama-3.3-70B-Instruct counts
again from a prompt with nine worked examples, and Llama's count is used. Other incidents get no
death count. About 3% of them had deaths, mostly kidnappings.

**Comparison models.** The Model Performance tab compares ConfliBERT with five other encoders
(BERT, DistilBERT, ELECTRA, RoBERTa and XLNet) fine-tuned the same way, and with GPT-4.1 mini.
GPT-4.1 mini is not fine-tuned. Its prompt gives the category definitions and a few labeled
examples (three for actor, five for action and target), which is called few-shot prompting. The
learning curves retrain each encoder on 3% to 100% of the training set. The other encoders were
trained without the extra weight on rare targets, which explains most of ConfliBERT's lead on the
rarest targets.

## Scores

All scores are on held-out test sets that the models never saw in training. These hold 992
incidents for actor, 986 for action, 982 for target and 859 armed assaults and bombings for deaths.

- **Precision** is the share of the model's labels that are correct.
- **Recall** is the share of the human labels that the model also assigned.
- **F1** combines precision and recall into one score from 0 to 1.
- **Weighted F1** (actor) averages the F1 of each label, weighted by how common the label is.
- **Micro F1** (action and target) pools every label decision before computing F1.
- **Macro F1** averages the labels equally, so rare labels count as much as common ones.
- **Mean absolute error** is the average number of deaths by which a count is off.

## Low-Confidence Flags

The Code a Report tab flags a coding as low confidence when the actor model's top probability is
under 0.80, or when an action or target label's probability is within 0.20 of its threshold or no
label passes it. On the test sets, 4% of actor codings are flagged, and they are right 44% of the
time against 97% for the rest. For action the figures are 8%, 48% and 92%, and for target 19%,
38% and 89%. The cutoffs were chosen on these same test sets. On the model-coded reports the map
shows, the flag marks 7% of actor codings, 8% of action and 17% of target.

## Sources and Credits

- Incident reports from the [South Asia Terrorism Portal](https://www.satp.org), under its
  [terms of use](https://www.satp.org/disclaimer).
- The coded data, the actor, action and target models and their evaluation come from Teitelbaum,
  Shaik and Sharma (2026), ["The Limits and Promise of Automated Event Coding: Evidence from the
  South Asia Terrorism Portal"](https://dx.doi.org/10.2139/ssrn.6163986), SSRN Working Paper.
  The coded data are released under CC BY 4.0.
- The death-count model and its evaluation come from Teitelbaum (2026), ["From Narratives to Numbers:
  Evaluating Automated Fatality Count Extraction for Conflict Event Data"](https://github.com/gw-code-satp/satp-death-counts),
  working paper presented at the APSA Virtual Research Meeting, April 2026.
- District boundaries and population from SHRUG 2.2 (Asher, Lunt, Matsuura and Novosad 2021),
  CC BY-NC-SA 4.0. Map tiles by Esri.
- Village and town points from SHRUG 2.2 and, for 413 places, from
  [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL).
- Code for the app at [github.com/gw-code-satp/maoist-conflict-monitor](https://github.com/gw-code-satp/maoist-conflict-monitor).
  Code for training the models and for the papers is in the project's other repositories at
  [github.com/gw-code-satp](https://github.com/gw-code-satp).
  The models are on the [Hugging Face Hub](https://huggingface.co/gw-code-satp).
"""


def layout():
    return html.Div(className="about", children=dcc.Markdown(TEXT, link_target="_blank"))
