# Provenance of the pilot's conversation files

The files are not kept in this repository. `make pilot-data` makes them again, in
`.cache/twin-llm-pipeline/out/`, and the sha256 values below tell whether they are the same.

Made on 2026-12-02 (UTC) with the Open Science Foundation's TwinLLM training-data
pipeline, unmodified, following `docs/training-data.md` ("On the GPU machine").
No conversation was written or edited by hand; no file of the clone was changed
(`git status --porcelain` was empty after the run). `make_conversations.sh` in this
folder is the command record. It was also run once end to end in a second, empty
directory with its own database container and gave byte-identical output (below).

## Source

| What | Value |
| --- | --- |
| Repository | https://github.com/Opening-Science/twin-llm (Apache-2.0 for TwinLLM's own work, see its `NOTICE`) |
| Commit | `043032c5cf75095b17e70673bf19df4d8c1b336c` (2026-12-02 12:14:21 +0100, "add Berk and Paul as Codeowners (#1002)") |
| open-twin (repo dependency, `bun run sync:open-twin`) | `27ccbd40db282050c79d902c793de2863fb42332`, the SHA pinned in `scripts/sync-open-twin.sh` |
| Synthea | v4.0.0, `synthea-with-dependencies.jar`, sha256 `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1` (as `manifest.json` reports it; `sha256sum` of the downloaded jar gives the same) |
| Conversation generator | `scripts/training-data/build-conversations.ts`, `generator_version` "2" |
| Wearable generator | `twinllm-synthetic-wearables` v3.1 (the default) |
| System prompt | `twin-system-prompt/synthetic/no-wearables`, sha256 `5e94971542d1b0ea33f1210cfa241828e06212c408c5af74aa4de1a71b55c288` (one prompt for all records) |

## Cohort

| What | Value |
| --- | --- |
| Cohort id | `synthea-v4-seed4242` (the docs' training cohort) |
| Command | `bun run synthea:generate -- --preset training --population 800` |
| Seed / clinician seed | 4242 / 4243 (fixed by the preset) |
| Ages, state | 40-75, Massachusetts |
| Reference and end date | 20260101 / 20260101, JVM in UTC, 1 generator thread |
| Population asked | 800 |
| Patient files obtained | 922 (800 living + 122 deceased; Synthea also exports people who died) |
| Synthea `contentSha256` | `cb5f4f64abd485bf6d11e613fb6c9478bfdf6148de02a1117cfaa5fcc7a18a9b` (same in both runs) |
| Synthea `configSha256` | `465c563645934f50067594585ba00e03ec61e2295a8a82baae1135144df859bf` |
| FHIR size | 3.6 GB (about 3.9 MB per file) |
| Wearable series | 800 subjects (the living), 691,500 readings, 90 days ending 2026-10-01, seed 4242 (from the manifest), 579 MB; condition effects: atrial fibrillation 8, heart failure 4, stroke 3, sleep apnea 58 |
| Warehouse after ingest | 922 subjects (all `is_synthetic`), 1,722 bundles (922 + 800), 0 rejected, 1,180,031 numeric and 119,595 non-numeric observations, 39,398 conditions, 49,146 medication requests; database 896 MB |
| Subjects in the conversation set | 922 (the generator reads every subject of the cohort; the 122 deceased get clinical questions only) |
| Conversations | 8,221 (seed 4242, anchor day 2026-10-01, all 17 default families, no `--track`, no `--genome`, no `--inline-tools`) |
| Split (`bun run training:split`, defaults: seed 1, template share 0.1, code share 0.1, subject share 0.02) | 6,425 train / 1,796 validation; held out 8 template groups and 4 LOINC codes (2093-3, 2143-6, 33863-2, 39156-5); validation by reason: template 631, code 1,095, subject 190 |

Why this cohort and not a private seed: a custom cohort (seed 3401, clinician seed
4401) was the preferred route, and `synthea:generate` accepts it
(`--population 800 --seed 3401`, cohort id `synthea-v4-seed3401`). But the rest of
the pipeline only reads cohort ids on a hardcoded allowlist (`SYNTHETIC_COHORTS`,
`packages/query-tools/scope.ts`), with no flag, environment variable or config to
extend it, and ingest also refuses a folder whose manifest names another cohort
than `--cohort`. Both refusals were reproduced:

    Cohort "synthea-v4-seed3401" is not allowed. Use one of: open-twin-synthea-trimmed-3, synthea-v4-seed42, synthea-v4-seed4242, synthea-v4-seed9001, synthea-v4-seed42-10k, synthea-v4-s7, synthea-v4-1m-af, synthea-v4-seed1001 … synthea-v4-seed1100.
    Cohort "synthea-v4-seed3401" is not an allowed synthetic cohort.

So, without patching their source, the fallback was used: `--preset training
--population 800`. Consequence: this set shares its seed and cohort id with the
docs' 10,000-person training cohort while holding 922 people. Whether these
people are the same as the first people of a 10,000-person run was not checked,
so treat the two as overlapping and do not mix this set with one made from the
full preset under the same id. The evaluation cohort (seed 42) was not
generated, ingested or read at any point.

## Tools

| Tool | Version |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0-38-generic, x86_64, 8 threads, 30 GB RAM |
| Bun | 1.4.2 (`1.4.2+744846f84`), official install script with `bun-v1.4.2`; binary sha256 `a83d263767d839e4d2649ca8e35d07159c7afc99afdc96d731ced29e056dda0c` |
| Java | Eclipse Temurin 21.0.13.1+2 LTS (`OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz`, sha256 `bb8a93f9ae6e7a693b2b721e85dbeff26ae1a77447985a8d7afcdd9c7cf6222e`); manifest `javaVersion` `21.0.13.1+2-LTS` |
| Node.js | v24.21.0 (the repo's `engines` ask for `>=26 <27`; nothing failed on 24, so no other Node was installed) |
| Postgres | image `pgvector/pgvector:pg16`, digest `sha256:484e838076e04939d27d3e176e91c86eea96236126023be8d3059761122e579f`; PostgreSQL 16.16, pgvector 0.8.7 |
| Docker | 29.8.0 |
| Prisma | 7.9.1 (from `bun.lock`); 32 migrations applied |

Database: a Postgres container the script starts, bound to `127.0.0.1` only, with a
throwaway password.

## Output files

| File | Bytes | Lines | sha256 |
| --- | ---: | ---: | --- |
| `synthea-v4-seed4242.jsonl` | 40,309,838 | 8,221 | `5233e16f99082326fc4453255cdff00ff6b0f7f9babf50a21a36331946f9f10f` |
| `synthea-v4-seed4242.meta.jsonl` | 5,176,479 | 8,221 | `6c2dd23da79fae71245dc5ac86cc16505715bfe28fc70d4d75e7c26906535613` |
| `synthea-v4-seed4242.manifest.json` | 54,748 | | `187312654a0c73f505f1840bb81ba4b4a9693f654640f187e7f5e75653983871` |
| `synthea-v4-seed4242.stats.json` | 9,610 | | `66ecd7394034e60ddbf3cbc5cd7b28728d7776dda57f0e275becbcfd4b83082f` |
| `synthea-v4-seed4242.train.jsonl` | 31,080,314 | 6,425 | `0a0876bbfbf4669b88c1078164729d20dac61a69b6157744cadb85174cca061a` |
| `synthea-v4-seed4242.train.meta.jsonl` | 4,033,022 | 6,425 | `6aaf30c3d981be3e66cbec141d9efb7aaaaad504bfb17fb3ce75cf0aae535cde` |
| `synthea-v4-seed4242.val.jsonl` | 9,229,524 | 1,796 | `1d58cc81e419e9f1b1c3dc69ebeda9e1031db6f584fc91dc95e7e5ea722c357e` |
| `synthea-v4-seed4242.val.meta.jsonl` | 1,195,883 | 1,796 | `9177f28eab600b3014b4d55131b9108dda8b87242e9c8f0f32831692f7c9484a` |
| `synthea-v4-seed4242.split.json` | 19,434 | | `139d8024b133872b872f77c6ca17d5541b35dd30c929e9e63c95a5a05f7467c4` |

The files were written by the generator to `twin-llm/training-data/out/` (its
default) and copied to the script's output folder (`$WORK/out`) with `cp -p`; the
copies were checked against the originals by sha256. The `files` paths inside `manifest.json` and `split.json` are
therefore the generator's relative paths (`training-data/out/...`).

## Reproducibility, as checked

1. The generator was run a second time on the same database with `--out` in a
   scratch folder: `.jsonl`, `.meta.jsonl` and `.stats.json` were byte-identical;
   `.manifest.json` differed only in its `files` paths.
2. `make_conversations.sh` was then run from nothing in a second directory (new
   clone, new tool installs, new Synthea run, a second container on port 55433
   with its own volume). Synthea's `contentSha256` and all nine output sha256
   values were identical to the table above. That directory, container and
   volume were removed afterwards.

Not checked: another CPU architecture (the repo's docs say arm64 gives different
Synthea output), another Node, Bun, Java or Postgres version.

## Wall-clock time per step

Measured on the machine above while another CPU-heavy job was running (load
average 3 to 7). First column: the original run; second: the script's own run.

| Step | First run | Script run |
| --- | ---: | ---: |
| Tool installs (Bun, JDK), `git clone`, `docker pull` | not timed (about 1 min) | not timed |
| `bun run sync:open-twin` | 44 s | 44 s |
| `bun install --frozen-lockfile` | 37 s | 38 s |
| `bun run synthea:generate -- --preset training --population 800` | 370 s | 374 s |
| `bun run wearables:generate` | 21 s | 18 s |
| `bunx prisma migrate deploy` | 4 s | 3 s |
| ingest `fhir` (922 files, `--workers 3`) | 147 s | 150 s |
| ingest `wearables` (800 series, `--workers 3`) | 82 s | 85 s |
| `bun run training:conversations` | 70 s | 70 s |
| `bun run training:split` | 1 s | 1 s |
| Whole script, fresh directory | | 816 s |

In the first run `prisma migrate deploy` ran while Synthea was still generating
(they do not depend on each other); the script runs the steps in the doc's order.

## Deviations from docs/training-data.md, and why

1. **Population 800 instead of the preset's 10,000** (`--population 800`), to keep
   the pilot small. The script documents `--preset training --population <n>` itself.
2. **Cohort route**: preset `training` (seed 4242) instead of a private seed,
   because of the allowlist (above). No source was patched.
3. **`bun run sync:open-twin` before `bun install`**. Not in the training-data doc,
   but `package.json` depends on `file:.open-twin/packages/*`; the step is the
   repo's own (`docs/runbook.md`, "open-twin sync") and clones
   Opening-Science/open-twin at its pinned SHA from github.com.
   `bun run setup:local` was not used.
4. **`--workers 3` on both ingest commands** (the doc's command has no flag, so it
   would use CPU cores − 1 = 7), to leave room for the other job on the machine.
5. **`.env.training`** is `.env.synthetic.example` with two lines changed:
   `DATABASE_URL` (the doc says so) and `TWINLLM_STATE_DIR`, whose example value
   is a `/home/YOU/...` placeholder; it points at an empty folder under the work
   directory. Nothing was written to it.
6. **Postgres 16 with pgvector in Docker** (`pgvector/pgvector:pg16`, the image the
   repo's own docs name) rather than a host Postgres; the doc only asks for "a
   fresh Postgres with pgvector".
7. **Node 24.21.0** instead of the Node 26 the repo asks for. No step failed.
8. **Bun install**: the official script was run with `SHELL=/bin/sh` so that it
   does not edit `~/.bashrc`; that also skips the step that creates `bunx`, so the
   `bunx -> bun` link was made by hand.
9. **Caches kept out of the home directory** with `BUN_INSTALL_CACHE_DIR`,
   `BUN_RUNTIME_TRANSPILER_CACHE_PATH` and `XDG_CACHE_HOME` (Prisma's engine
   download).
10. **Telemetry off**: `DO_NOT_TRACK=1`, `CHECKPOINT_DISABLE=1`,
    `NEXT_TELEMETRY_DISABLED=1`; `HUSKY=0` so no git hook is installed in the clone.
11. **The database was not dropped** when the files were written (the doc says to drop it), so
    that the conversations can be made again without a new ingest.
12. **No human check yet.** The doc asks that a person read at least 50
    conversations (every family) before any training run and record who checked.

Network use: github.com (twin-llm, open-twin, the Synthea jar, the Temurin
tarball, the Bun release the install script fetches), bun.sh, registry.npmjs.org,
binaries.prisma.sh (Prisma's schema engine, fetched by the npm dependency) and
Docker Hub; once, by hand, api.adoptium.net and api.github.com to look up the
current Temurin 21 and Bun release names (anonymous GET requests).
`.env.training` keeps `LOCAL_ONLY=true` and holds no key; no model, no Ollama and
no hosted service was used.

## Where the output differs from what the docs say

- **Tools list**: the docs say "the twelve tools a chat request sends"; the
  manifest's `tools` at this commit has 30 (the query tools, wearable tools,
  view tools, `gbd_population`, `guideline_search`, `knowledge_search`). Only 7
  are ever called in these conversations: `subject_window`, `latest_by_loinc`,
  `trend`, `baseline_deviation`, `compare_windows`, `coverage`, `convert_unit`.
- **Size**: the docs give about 6 conversations per subject and about 3.7 KB per
  record (all-ages 1M batch). Here: 8.9 per subject and a median line of 4,803
  bytes (mean 4,903).
- **`subject_ref` in the meta line is not always the subject a line was made
  for.** For 527 of 8,221 lines it is the ref the question names, by design of
  three families: `odd_ref` (188 lines with a ref that is not in the cohort, 103
  with `null`), `out_of_cohort` (106, an unknown ref) and `other_person` (130,
  `null`). The other 7,694 lines carry a ref of the cohort. The generator writes
  one subject at a time in ascending `subject_ref` order and every subject's
  block starts with a `latest_value` line that carries its ref (checked: 922
  contiguous blocks, sorted, each starting with `latest_value`), so a line whose
  `subject_ref` is `null` or not in the cohort belongs to the nearest earlier
  line with an in-cohort ref. This holds for the full file, not for the train and
  validation files, where the split has removed lines.

## Licence and notice, as far as the repository states it

The repository does not put a separate licence on the generated conversation
files. What it says:

- `docs/training-data.md`, "Licences": "Synthea is Apache-2.0 (v4.0.0, pinned in
  `infrastructure/local-artefacts.ts`). Its output is synthetic and ours to use."
- `NOTICE`, "Synthea": Synthea is "Copyright The MITRE Corporation and
  contributors, licensed under the Apache License, Version 2.0. The JAR is not
  part of this repository ... Records it generates are synthetic."
- `NOTICE`, first paragraph: TwinLLM is "Copyright 2026 Open Science Stiftung
  (Open Science Foundation)", "released ... under the Apache License, Version 2.0
  for TwinLLM original work". The system prompt, the tool definitions and the
  question and answer templates that appear in every record are that work.
- `NOTICE`, "Anchor biomarker catalogue": "LOINC codes and names are ©
  Regenstrief Institute, Inc., used under the LOINC licence
  (https://loinc.org/license/)". The records contain LOINC codes and measure
  names.
- `docs/training-data.md`, "Synthetic only": the data is synthetic, for research;
  subjects are named by `subject_ref` only.

This is a reading of the repository's text, not legal advice.
