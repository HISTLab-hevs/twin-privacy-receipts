# SPDX-License-Identifier: MIT
"""Turn Synthea CSV exports into one small table per cohort, plus a manifest.

One row per adult visit with vitals:
    person, date, age, male, bmi, sbp, dbp, label
label = 1 if the person has an active prediabetes or type 2 diabetes diagnosis on that date.
Glucose and HbA1c are left out on purpose: Synthea uses them to diagnose the label.

Only the standard library is used, so the step is easy to audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

VITALS = {"39156-5": "bmi", "8480-6": "sbp", "8462-4": "dbp"}
LABEL_CODES = {"714628002", "44054006"}  # Prediabetes; Diabetes mellitus type 2
FEATURES = ["age", "male", "bmi", "sbp", "dbp"]
MIN_AGE = 18


def _day(s: str) -> date:
    return date.fromisoformat(s[:10])


def build_rows(csv_dir: Path, cohort: str) -> list[dict]:
    patients = {}
    with (csv_dir / "patients.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            patients[r["Id"]] = (_day(r["BIRTHDATE"]), r["GENDER"] == "M")

    spans = defaultdict(list)  # patient -> [(start, stop or None)]
    with (csv_dir / "conditions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["CODE"] in LABEL_CODES:
                spans[r["PATIENT"]].append((_day(r["START"]), _day(r["STOP"]) if r["STOP"] else None))

    visits = defaultdict(dict)  # (patient, day) -> {bmi, sbp, dbp}
    with (csv_dir / "observations.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            name = VITALS.get(r["CODE"])
            if name:
                visits[(r["PATIENT"], _day(r["DATE"]))][name] = float(r["VALUE"])

    # Stable pseudonymous ids: order of first appearance in patients.csv
    pid = {p: f"{cohort}-{i:04d}" for i, p in enumerate(patients)}
    rows = []
    for (patient, day), v in sorted(visits.items(), key=lambda kv: (pid[kv[0][0]], kv[0][1])):
        if len(v) < 3:
            continue
        birth, male = patients[patient]
        age = (day - birth).days / 365.25
        if age < MIN_AGE:
            continue
        active = any(start <= day and (stop is None or day < stop) for start, stop in spans[patient])
        rows.append({
            "person": pid[patient], "date": day.isoformat(), "age": round(age, 2), "male": int(male),
            "bmi": round(v["bmi"], 2), "sbp": round(v["sbp"], 1), "dbp": round(v["dbp"], 1),
            "label": int(active),
        })
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--synthea-version", required=True)
    ap.add_argument("--reference-date", required=True)
    ap.add_argument("--end-date", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--age", required=True)
    ap.add_argument("--cohorts", nargs="+", required=True, help="name:seed:clinician_seed:population")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generator": {"synthea_version": args.synthea_version, "jar": "synthea-with-dependencies.jar",
                      "jar_sha256": args.jar_sha256, "reference_date": args.reference_date,
                      "end_date": args.end_date, "state": args.state, "age_filter": args.age,
                      "properties_sha256": sha256_file(Path(__file__).with_name("synthea.properties"))},
        "extractor_sha256": sha256_file(Path(__file__)),
        "features": FEATURES,
        "label": "active prediabetes (SNOMED 714628002) or type 2 diabetes (44054006) on the visit date",
        "cohorts": {},
    }
    for spec in args.cohorts:
        name, seed, cseed, pop = spec.split(":")
        rows = build_rows(args.raw / name / "csv", name)
        path = args.out / f"{name}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["person", "date", *FEATURES, "label"])
            w.writeheader()
            w.writerows(rows)
        people = {r["person"] for r in rows}
        manifest["cohorts"][name] = {
            "seed": int(seed), "clinician_seed": int(cseed), "population": int(pop),
            "people": len(people), "rows": len(rows),
            "positive_rate": round(sum(r["label"] for r in rows) / max(1, len(rows)), 4),
            "file": path.name, "sha256": sha256_file(path),
        }
        print(f"{name}: {len(people)} people, {len(rows)} visits")

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
