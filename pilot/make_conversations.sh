#!/usr/bin/env bash
# make_conversations.sh
#
# Runs the Open Science Foundation's TwinLLM synthetic training-data pipeline
# (docs/training-data.md, "On the GPU machine") at small scale, unmodified, from
# a fresh clone to the conversation files. Every command below is the one that
# was run on 2026-12-02 to produce the pilot's conversation files, which are not
# kept in this repository (the script writes them to $WORK/out); see
# PROVENANCE.md for versions, hashes, timings and deviations.
#
# Needs (not installed by this script): Linux x86_64, bash, git, curl, tar,
# python3, shasum (perl), Node.js (24.21.0 was used; the repo asks for 26), and
# Docker usable without sudo. Installs user-local, under $WORK/tools only:
# Bun 1.4.2 and Temurin JDK 21. Needs about 8 GB of disk and network access to
# github.com, bun.sh, registry.npmjs.org and Docker Hub. No accounts, no keys,
# no model downloads.
#
#   bash make_conversations.sh                 # everything under ./twin-llm-pipeline
#   WORK=/some/dir PG_PORT=55432 bash make_conversations.sh
#
# Re-running is safe: the clone and tools are reused, Synthea regenerates the
# same files, ingest skips bundles it already has (by sha256), and the generator
# rewrites the same output.
set -euo pipefail

# ---- settings ---------------------------------------------------------------
WORK="${WORK:-$PWD/twin-llm-pipeline}"        # everything lives here
TWINLLM_REPO="https://github.com/Opening-Science/twin-llm"
TWINLLM_COMMIT="043032c5cf75095b17e70673bf19df4d8c1b336c"   # HEAD on 2026-12-02
BUN_VERSION="1.4.2"                            # package.json "packageManager": "bun@1.4.2"
JDK_URL="https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz"
JDK_SHA256="bb8a93f9ae6e7a693b2b721e85dbeff26ae1a77447985a8d7afcdd9c7cf6222e"
PG_IMAGE="pgvector/pgvector:pg16@sha256:484e838076e04939d27d3e176e91c86eea96236126023be8d3059761122e579f"
PG_CONTAINER="${PG_CONTAINER:-twinllm-pg}"
PG_VOLUME="${PG_VOLUME:-twinllm-pgdata}"
PG_PORT="${PG_PORT:-55432}"                    # host port, bound to 127.0.0.1 only
PG_USER="twinllm"
PG_PASSWORD="twinllm-throwaway"                # local throwaway, not a secret
PG_DB="twin_llm_training"
# The cohort. The pipeline only accepts allowlisted cohort ids (SYNTHETIC_COHORTS
# in packages/query-tools/scope.ts); a custom seed (e.g. 3401) is refused by
# warehouse:ingest and training:conversations, so this is the documented
# training cohort (preset "training": seed 4242, clinician seed 4243, ages
# 40-75) at a smaller population. NEVER use the eval cohort (seed 42).
COHORT="synthea-v4-seed4242"
POPULATION="${POPULATION:-800}"                # living people; Synthea also exports the deceased
INGEST_WORKERS="${INGEST_WORKERS:-3}"          # default would be CPU cores - 1

REPO="$WORK/twin-llm"
OUT="$WORK/out"
LOGS="$WORK/logs"
mkdir -p "$WORK/tools" "$OUT" "$LOGS" "$WORK/state"
chmod 700 "$WORK/state"

export PATH="$WORK/tools/bun/bin:$WORK/tools/jdk/bin:$PATH"
export JAVA_HOME="$WORK/tools/jdk"
export BUN_INSTALL="$WORK/tools/bun"
# Keep every cache under $WORK instead of the home directory: bun's package
# cache (~/.bun/install/cache), bun's transpiler cache (~/.bun/install/cache/@t@)
# and Prisma's engine download (~/.cache/prisma, moved by XDG_CACHE_HOME).
export BUN_INSTALL_CACHE_DIR="$WORK/tools/bun-cache"
export BUN_RUNTIME_TRANSPILER_CACHE_PATH="$WORK/tools/bun-transpiler-cache"
export XDG_CACHE_HOME="$WORK/tools/xdg-cache"
# No telemetry or update checks (Prisma's checkpoint, Bun, Next), no git hooks.
export DO_NOT_TRACK=1 CHECKPOINT_DISABLE=1 NEXT_TELEMETRY_DISABLED=1 HUSKY=0

step() { # step <name> <command...>: run, log to $LOGS/<name>.log, print wall-clock time
  local name="$1" start rc
  shift
  start=$(date +%s)
  echo "== $name"
  set +e
  "$@" >"$LOGS/$name.log" 2>&1
  rc=$?
  set -e
  echo "   exit=$rc, $(($(date +%s) - start)) s, log: $LOGS/$name.log"
  if [[ $rc -ne 0 ]]; then
    tail -n 20 "$LOGS/$name.log"
    exit "$rc"
  fi
}

# ---- 1. tools (user-local) --------------------------------------------------
if [[ ! -x "$WORK/tools/bun/bin/bun" ]]; then
  # Official install script, pinned release. SHELL=/bin/sh makes the script skip
  # editing ~/.bashrc; that also skips "bun completions", which is what normally
  # creates the bunx link, so it is made by hand below.
  curl -fsSL https://bun.sh/install -o "$WORK/tools/bun-install.sh"
  SHELL=/bin/sh bash "$WORK/tools/bun-install.sh" "bun-v$BUN_VERSION"
fi
ln -sf bun "$WORK/tools/bun/bin/bunx"
[[ "$(bun --version)" == "$BUN_VERSION" ]] || { echo "bun $BUN_VERSION expected, found $(bun --version)"; exit 1; }

if [[ ! -x "$WORK/tools/jdk/bin/java" ]]; then
  curl -fsSL -o "$WORK/tools/temurin21.tar.gz" "$JDK_URL"
  echo "$JDK_SHA256  $WORK/tools/temurin21.tar.gz" | sha256sum -c -
  mkdir -p "$WORK/tools/jdk"
  tar -xzf "$WORK/tools/temurin21.tar.gz" -C "$WORK/tools/jdk" --strip-components=1
fi
java -version 2>&1 | head -n 1
node --version

# ---- 2. the repository at the pinned commit ---------------------------------
if [[ ! -d "$REPO/.git" ]]; then
  git clone "$TWINLLM_REPO" "$REPO"
fi
cd "$REPO"
git checkout --quiet "$TWINLLM_COMMIT"
[[ "$(git rev-parse HEAD)" == "$TWINLLM_COMMIT" ]]
[[ -z "$(git status --porcelain)" ]] || { echo "the clone has local changes; the generator must run unmodified"; exit 1; }

# package.json depends on file:.open-twin/packages/*, which the repo's own
# script checks out and builds from Opening-Science/open-twin at its pinned SHA
# (27ccbd40...; docs/runbook.md, "open-twin sync"). Not in docs/training-data.md,
# but "bun install" cannot resolve without it.
if [[ "$(cat .open-twin/OPEN_TWIN_SHA 2>/dev/null || true)" != "27ccbd40db282050c79d902c793de2863fb42332" ]]; then
  step 01-sync-open-twin bun run sync:open-twin
fi
# postinstall runs "prisma generate" and scripts/flatten-open-twin.sh; Prisma
# downloads its schema-engine binary (binaries.prisma.sh) on first use.
# "bun run setup:local" is deliberately NOT used (it fetches anatomy assets, the
# eval cohort and writes .env.local).
step 02-bun-install bun install --frozen-lockfile

# ---- 3. Synthea cohort (Java 21+, downloads the pinned v4.0.0 jar, checks its sha256)
bun run synthea:generate -- --preset training --population "$POPULATION" --dry-run
step 03-synthea bun run synthea:generate -- --preset training --population "$POPULATION"
cat ".synthea/$COHORT/manifest.json"

# ---- 4. synthetic wearable series (one bundle per living subject; seed from the manifest)
step 04-wearables bun run wearables:generate -- --in ".synthea/$COHORT/fhir"
tail -n 4 "$LOGS/04-wearables.log"

# ---- 5. a fresh Postgres with pgvector for this cohort only ------------------
if docker container inspect "$PG_CONTAINER" >/dev/null 2>&1; then
  docker start "$PG_CONTAINER" >/dev/null
else
  docker run -d --name "$PG_CONTAINER" \
    -e POSTGRES_USER="$PG_USER" -e POSTGRES_PASSWORD="$PG_PASSWORD" -e POSTGRES_DB="$PG_DB" \
    -p "127.0.0.1:$PG_PORT:5432" -v "$PG_VOLUME:/var/lib/postgresql/data" \
    "$PG_IMAGE" >/dev/null
fi
# Wait on TCP inside the container: during first start the image runs a
# temporary socket-only server, which a plain pg_isready would mistake for ready.
for _ in $(seq 1 120); do
  docker exec "$PG_CONTAINER" pg_isready -h 127.0.0.1 -U "$PG_USER" -d "$PG_DB" >/dev/null 2>&1 && break
  sleep 1
done
docker exec "$PG_CONTAINER" pg_isready -h 127.0.0.1 -U "$PG_USER" -d "$PG_DB"

# ---- 6. .env.training: a copy of .env.synthetic.example, two lines changed ---
# DATABASE_URL -> the container above; TWINLLM_STATE_DIR -> a folder under $WORK
# (the example's /home/YOU/... placeholder must be replaced by an absolute path).
# DATA_MODE=synthetic, LOCAL_ONLY=true and the rest stay as the example has them.
cp .env.synthetic.example .env.training
sed -i \
  -e "s|^DATABASE_URL=.*|DATABASE_URL=postgresql://$PG_USER:$PG_PASSWORD@127.0.0.1:$PG_PORT/$PG_DB|" \
  -e "s|^TWINLLM_STATE_DIR=.*|TWINLLM_STATE_DIR=$WORK/state|" \
  .env.training
grep -q '^DATA_MODE=synthetic$' .env.training

migrate() {
  DATABASE_URL="$(grep '^DATABASE_URL=' .env.training | cut -d= -f2-)" bunx prisma migrate deploy
}
step 05-migrate migrate

# ---- 7. ingest: Synthea records, then the wearable series --------------------
# As in the doc, plus --workers (the default, cores - 1, was too much for a
# shared machine). The wearables folder also holds the generator's
# manifest.json; ingest ignores it.
for dir in fhir wearables; do
  step "06-ingest-$dir" bun --env-file=.env.training \
    --preload ./features/chat/response/preload-server-only.mjs \
    scripts/warehouse/ingest.ts ".synthea/$COHORT/$dir" --cohort "$COHORT" --workers "$INGEST_WORKERS"
  grep -E '^(Bundles:|Cohort )' "$LOGS/06-ingest-$dir.log"
done

# ---- 8. conversations (generator defaults: all default families, no --track, no --genome)
# Writes training-data/out/<cohort>.jsonl, .meta.jsonl, .manifest.json, .stats.json
step 07-conversations bun run training:conversations -- --cohort "$COHORT"
cat "$LOGS/07-conversations.log"

# ---- 9. train/validation split (files only, no database; defaults: seed 1,
# template share 0.1, code share 0.1, subject share 0.02)
step 08-split bun run training:split -- --in "training-data/out/$COHORT.jsonl"
cat "$LOGS/08-split.log"

# ---- 10. hand over the files, stop the database (the volume is kept) ---------
cp -p training-data/out/"$COHORT".* "$OUT"/
docker stop "$PG_CONTAINER" >/dev/null
(cd "$OUT" && sha256sum "$COHORT".*)
echo "Done: $OUT"
