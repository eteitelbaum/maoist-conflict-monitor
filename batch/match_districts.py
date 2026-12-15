"""Match SATP's district names (scraped, 2017 on) to 2011 Census districts, the map's districts.

    python batch/match_districts.py ~/Documents/gw-code-satp/data/satp-scrape/entries.csv

Also writes entry_districts_2011.csv next to the scrape (entry IDs and district IDs, no text).
An entry is placed in a district only when its tags name exactly one 2011 district. Entries that
name several districts are left unplaced, like entries that name none, because it is not clear
where the event happened.

Reads only the `districts` column of the scrape ("state/District;state/District"), no report
text, and writes batch/district_crosswalk_satp_2011.csv with one row per SATP district:

    satp_state, satp_district   SATP's state slug and district name, as on its district pages
    entries                     scraped entries tagged with it
    pc11_state_id, pc11_district_id, district_name_2011   the 2011 district (SHRUG IDs)
    method      exact          same name as in 2011 (or one of the names SATP gives, "Kabirdham/ Kawardha")
                close          a close spelling (difflib ratio 0.8 or more), checked by hand
                spelling       a different 2011 name for the same district (SPELLINGS below)
                new_district   a district created after 2011, mapped to the 2011 district it came from
                satp_state     SATP files it under the wrong state (PARENTS below names the right one)
    review      True when a new district was carved from more than one 2011 district; it is mapped
                to the one most of it (and most of its Maoist violence) came from

Telangana did not exist in 2011, so its districts match within 2011 Andhra Pradesh. SATP lists some
districts under both states (Karimnagar, Khammam); both rows get the same 2011 district.
"""

import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "client" / "assets"

STATE_IDS = {  # SATP state slug -> 2011 state ID
    "andhrapradesh": "28", "telangana": "28", "chhattisgarh": "22", "jharkhand": "20", "odisha": "21",
    "bihar": "10", "maharashtra": "27", "kerala": "32", "madhyapradesh": "23", "westbengal": "19",
    "tamilnadu": "33", "karnataka": "29", "uttarpradesh": "09", "uttarakhand": "05", "delhi": "07",
    "himachalpradesh": "02", "gujarat": "24", "haryana": "06", "rajasthan": "08",
}

SPELLINGS = {  # (state slug, SATP name) -> 2011 name, same district
    ("chhattisgarh", "Dantewada"): "Dakshin Bastar Dantewada",
    ("chhattisgarh", "Kanker"): "Uttar Bastar Kanker",
    ("jharkhand", "West Singhbhum"): "Pashchimi Singhbhum",
    ("jharkhand", "East Singhbhum"): "Purbi Singhbhum",
    ("bihar", "West Champaran"): "Pashchim Champaran",
    ("bihar", "East Champaran (Motihari)"): "Purba Champaran",
    ("bihar", "Kaimur (Bhabua)"): "Kaimur (Bhabua)",
    ("maharashtra", "Mumbai City"): "Mumbai",
    ("maharashtra", "Raigad"): "Raigarh",
    ("karnataka", "Bengaluru"): "Bangalore",
    ("karnataka", "Bangaluru urban"): "Bangalore",
    ("westbengal", "North 24 Parganas"): "North Twenty Four Parganas",
    ("westbengal", "South 24 Parganas"): "South Twenty Four Parganas",
    ("westbengal", "Burdwan"): "Barddhaman",
    ("westbengal", "Howrah"): "Haora",
    ("westbengal", "Hooghly"): "Hugli",
    ("odisha", "Balasore"): "Baleshwar",
    ("gujarat", "Dahod"): "Dohad",
    ("andhrapradesh", "YSR District, Kadapa (Cuddapah)"): "Y.S.R.",
    ("delhi", "South West Delhi"): "South West",
    ("delhi", "West Delhi"): "West",
    ("delhi", "South Delhi"): "South",
}

PARENTS = {  # (state slug, SATP name) -> (2011 state ID, 2011 name, method, review, note)
    # Chhattisgarh, districts created in 2012 and 2022
    ("chhattisgarh", "Sukma"): ("22", "Dakshin Bastar Dantewada", "new_district", False, "2012, from Dantewada"),
    ("chhattisgarh", "Kondagaon"): ("22", "Bastar", "new_district", False, "2012, from Bastar"),
    ("chhattisgarh", "Gariaband"): ("22", "Raipur", "new_district", False, "2012, from Raipur"),
    ("chhattisgarh", "Balrampur"): ("22", "Surguja", "new_district", False, "2012, from Surguja"),
    ("chhattisgarh", "Mohala Manpur"): ("22", "Rajnandgaon", "new_district", False, "2022, from Rajnandgaon"),
    # Telangana, districts created in 2016 and 2019 (all inside 2011 Andhra Pradesh)
    ("telangana", "Bhadradri Kothagudem"): ("28", "Khammam", "new_district", False, "2016, from Khammam"),
    ("telangana", "Mulugu"): ("28", "Warangal", "new_district", True,
                              "2019, mostly Warangal, but Venkatapuram and Wazeedu mandals were in Khammam in 2011"),
    ("telangana", "Jayashankar Bhoopalpally"): ("28", "Warangal", "new_district", True, "2016, mostly Warangal, part Karimnagar"),
    ("telangana", "Mahabubabad"): ("28", "Warangal", "new_district", True, "2016, mostly Warangal, part Khammam"),
    ("telangana", "Jangaon"): ("28", "Warangal", "new_district", True, "2016, mostly Warangal, part Nalgonda"),
    ("telangana", "Komaram Bheem Asifabad"): ("28", "Adilabad", "new_district", False, "2016, from Adilabad"),
    ("telangana", "Mancherial"): ("28", "Adilabad", "new_district", False, "2016, from Adilabad"),
    ("telangana", "Nirmal"): ("28", "Adilabad", "new_district", False, "2016, from Adilabad"),
    ("telangana", "Peddapalli"): ("28", "Karimnagar", "new_district", False, "2016, from Karimnagar"),
    ("telangana", "Jagtial"): ("28", "Karimnagar", "new_district", False, "2016, from Karimnagar"),
    ("telangana", "Rajanna Sircilla"): ("28", "Karimnagar", "new_district", False, "2016, from Karimnagar"),
    ("telangana", "Siddipet"): ("28", "Medak", "new_district", True, "2016, mostly Medak, parts Karimnagar and Warangal"),
    ("telangana", "Kamareddy"): ("28", "Nizamabad", "new_district", False, "2016, from Nizamabad"),
    ("telangana", "Yadadri Bhuvanagiri"): ("28", "Nalgonda", "new_district", False, "2016, from Nalgonda"),
    ("telangana", "Suryapet"): ("28", "Nalgonda", "new_district", False, "2016, from Nalgonda"),
    ("telangana", "Medchal"): ("28", "Rangareddy", "new_district", False, "2016, from Rangareddy"),
    ("telangana", "Jogulamba Gadwal"): ("28", "Mahbubnagar", "new_district", False, "2016, from Mahbubnagar"),
    ("telangana", "Nagarkurnool"): ("28", "Mahbubnagar", "new_district", False, "2016, from Mahbubnagar"),
    ("telangana", "Narayanpet"): ("28", "Mahbubnagar", "new_district", False, "2019, from Mahbubnagar"),
    # Andhra Pradesh, 2022
    ("andhrapradesh", "Alluri Sitarama Raju"): ("28", "Visakhapatnam", "new_district", True,
                                                ("2022, mostly the Paderu division of Visakhapatnam, also the Rampachodavaram "
                                                 "division of East Godavari and the Chintoor area, in Khammam in 2011")),
    # West Bengal, 2017
    ("westbengal", "Jhargram"): ("19", "Paschim Medinipur", "new_district", False, "2017, from Paschim Medinipur"),
    ("westbengal", "Purba Burdwan"): ("19", "Barddhaman", "new_district", False, "2017, from Barddhaman"),
    ("westbengal", "Paschim (West) Burdwan"): ("19", "Barddhaman", "new_district", False, "2017, from Barddhaman"),
    # SATP files three Andhra Pradesh districts under Madhya Pradesh
    ("madhyapradesh", "Krishna"): ("28", "Krishna", "satp_state", False, "an Andhra Pradesh district"),
    ("madhyapradesh", "Prakasam"): ("28", "Prakasam", "satp_state", False, "an Andhra Pradesh district"),
    ("madhyapradesh", "Kurnool"): ("28", "Kurnool", "satp_state", False, "an Andhra Pradesh district"),
}


def norm(text):
    return re.sub(r"[^a-z]", "", text.lower())


def main(entries_csv):
    tags = pd.read_csv(entries_csv, usecols=["districts"], keep_default_na=False)["districts"]
    counts = tags[tags != ""].str.split(";").explode().value_counts()
    shapes = pd.DataFrame([f["properties"] for f in
                           json.loads((ASSETS / "districts_2011.geojson").read_text())["features"]])
    ids = {(s, n): d for s, n, d in zip(shapes.pc11_state_id, shapes.district_name, shapes.pc11_district_id)}

    rows = []
    for key, n in counts.items():
        slug, name = key.split("/", 1)
        sid = STATE_IDS[slug]
        row = {"satp_state": slug, "satp_district": name, "entries": int(n), "pc11_state_id": sid,
               "district_name_2011": None, "method": None, "review": False, "note": ""}
        in_state = {norm(x): x for s, x in ids if s == sid}
        names = [name] + [a.strip() for a in re.split(r"[/()]", name) if len(a.strip()) > 2]
        if (slug, name) in PARENTS:
            sid2, name2, method, review, note = PARENTS[(slug, name)]
            row.update(pc11_state_id=sid2, district_name_2011=name2, method=method, review=review, note=note)
        elif (slug, name) in SPELLINGS:
            row.update(district_name_2011=SPELLINGS[(slug, name)], method="spelling")
        elif any(norm(a) in in_state for a in names):
            row.update(district_name_2011=in_state[next(norm(a) for a in names if norm(a) in in_state)],
                       method="exact")
        else:
            for a in names:
                close = difflib.get_close_matches(norm(a), in_state, n=1, cutoff=0.8)
                if close:
                    row.update(district_name_2011=in_state[close[0]], method="close")
                    break
        row["pc11_district_id"] = ids.get((row["pc11_state_id"], row["district_name_2011"]))
        if row["district_name_2011"] and row["pc11_district_id"] is None:
            sys.exit(f"no 2011 district named {row['district_name_2011']!r} in state {row['pc11_state_id']}")
        rows.append(row)

    out = pd.DataFrame(rows)[["satp_state", "satp_district", "entries", "pc11_state_id", "pc11_district_id",
                              "district_name_2011", "method", "review", "note"]]
    out = out.sort_values(["satp_state", "satp_district"])
    path = HERE / "district_crosswalk_satp_2011.csv"
    out.to_csv(path, index=False)

    matched = out.pc11_district_id.notna()
    print(f"{len(out)} SATP districts, {matched.sum()} matched; "
          f"{out[matched].entries.sum():,} of {out.entries.sum():,} entry-district tags")
    print(out.method.value_counts(dropna=False).to_string())
    if (~matched).any():
        print("unmatched:\n" + out[~matched].to_string(index=False))
    print(f"to review: {out.review.sum()} districts, {out[out.review].entries.sum()} tags")
    print(f"wrote {path}")

    # each entry: placed when its tags name exactly one 2011 district
    key = {f"{s}/{d}": i for s, d, i in zip(out.satp_state, out.satp_district, out.pc11_district_id)}
    e = pd.read_csv(entries_csv, usecols=["entry_id", "date", "districts", "district_source"], keep_default_na=False)
    ids = e.districts.map(lambda c: sorted({key[x] for x in c.split(";")}) if c else [])
    n = ids.str.len()
    e["pc11_district_id"] = [i[0] if len(i) == 1 else "" for i in ids]
    e["placed"] = n.map(lambda k: "one district" if k == 1 else ("several districts" if k else "no district"))
    e["review"] = e.pc11_district_id.isin(set(out[out.review].pc11_district_id)) & e.districts.map(
        lambda c: any(x in set((out.satp_state + "/" + out.satp_district)[out.review]) for x in c.split(";")))
    entry_path = Path(entries_csv).with_name("entry_districts_2011.csv")
    e[["entry_id", "date", "pc11_district_id", "placed", "district_source", "review"]].to_csv(entry_path, index=False)
    print(e.placed.value_counts().to_string())
    print(f"placed through a district flagged for review: {e.review.sum()}")
    print(f"wrote {entry_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
