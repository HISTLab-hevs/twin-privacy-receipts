#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Regenerate the three demo cohorts with the pinned Synthea release, then rebuild the tables.
# Needs Java 21+ (set JAVA=/path/to/java to use a specific one). Output: data/*.csv + data/manifest.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SYNTHEA_VERSION=v4.0.0
JAR_URL="https://github.com/synthetichealth/synthea/releases/download/${SYNTHEA_VERSION}/synthea-with-dependencies.jar"
JAR_SHA256=ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1
JAVA="${JAVA:-java}"
CACHE="$ROOT/.cache"
JAR="${SYNTHEA_JAR:-$CACHE/synthea-with-dependencies.jar}"
RAW="$CACHE/synthea-raw"
REFERENCE_DATE=20260101
END_DATE=20260101
STATE=Massachusetts
AGE=30-80

# name:seed:clinician_seed:population  (seeds chosen apart from TwinLLM's 42 and 1001-1100)
COHORTS=(
  "participants:3101:4101:800"
  "validation:3201:4201:300"
  "test:3301:4301:300"
)

sha256() { if command -v shasum >/dev/null; then shasum -a 256 "$1"; else sha256sum "$1"; fi | awk '{print $1}'; }

mkdir -p "$CACHE"
if [[ ! -f "$JAR" ]]; then
  echo "cohort: downloading Synthea ${SYNTHEA_VERSION}"
  curl -fsSL -o "$JAR" "$JAR_URL"
fi
[[ "$(sha256 "$JAR")" == "$JAR_SHA256" ]] || { echo "cohort: Synthea jar checksum mismatch" >&2; exit 1; }
"$JAVA" -version >/dev/null 2>&1 || { echo "cohort: Java 21+ is required (set JAVA=...)" >&2; exit 1; }

for spec in "${COHORTS[@]}"; do
  IFS=: read -r name seed cseed pop <<<"$spec"
  out="$RAW/$name"
  rm -rf "${out:?}" && mkdir -p "$out"
  echo "cohort: $name seed=$seed clinicianSeed=$cseed N=$pop age=$AGE"
  "$JAVA" -Duser.timezone=UTC -jar "$JAR" -c "$ROOT/scripts/synthea.properties" \
    -s "$seed" -cs "$cseed" -p "$pop" -r "$REFERENCE_DATE" -e "$END_DATE" -a "$AGE" \
    "--exporter.baseDirectory=$out/" "$STATE" >"$out.log" 2>&1
done

uv run --locked python "$ROOT/scripts/synthea_to_table.py" --raw "$RAW" --out "$ROOT/data" \
  --jar-sha256 "$JAR_SHA256" --synthea-version "$SYNTHEA_VERSION" \
  --reference-date "$REFERENCE_DATE" --end-date "$END_DATE" --state "$STATE" --age "$AGE" \
  --cohorts "${COHORTS[@]}"
