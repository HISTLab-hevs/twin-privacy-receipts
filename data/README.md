# Data

Three small tables of synthetic people, one row per adult visit with vital signs:

| File | Use | People | Visits |
|---|---|---|---|
| `participants.csv` | the people who join the federation (one device each) | 933 | 31,420 |
| `validation.csv` | public: the coordinator's evaluation, FedGP's fitness, feature scaling | 359 | 12,056 |
| `test.csv` | public: held-out people for the final usefulness check | 340 | 10,693 |

Columns: `person, date, age, male, bmi, sbp, dbp, label`. The label is 1 when the person has an active prediabetes (SNOMED 714628002) or type 2 diabetes (44054006) diagnosis on that date. Glucose and HbA1c are left out on purpose, because Synthea uses them to make that diagnosis.

## Where they come from

- Generator: [Synthea](https://github.com/synthetichealth/synthea) v4.0.0, `synthea-with-dependencies.jar`, SHA-256 `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1`. This is the same pinned release that [OpenTwin Synthea](https://github.com/Opening-Science/opentwin-synthea) and TwinLLM use.
- Settings: [`scripts/synthea.properties`](../scripts/synthea.properties). They match OpenTwin's deterministic settings (one generator thread, reference and end date 20260101, UTC). Only the export differs: CSV instead of FHIR, and the full history instead of the last 10 years.
- Cohorts: Massachusetts, ages 30–80 on the reference date, with populations of 800, 300 and 300. The seeds are 3101, 3201 and 3301 (clinician seeds 4101, 4201, 4301). They are deliberately different from the seeds TwinLLM uses, 42 and 1001–1100.
- [`manifest.json`](manifest.json) records the jar hash, settings hash, extractor hash, seeds, sizes and the SHA-256 of each table.

To regenerate everything (needs Java 21+), run:

```bash
make cohort
```

## Intended use

Every person here was invented by a simulation and says nothing about any real person. As required by OpenTwin Synthea's intended-use notice:

> Experimental software for research and non-medical wellness. Not intended for diagnosis, treatment or other medical decisions. Outputs may be incomplete or incorrect; research scores are not clinically validated assessments.

The tables are released under CC0-1.0.
