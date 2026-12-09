# Privacy Receipts

Privacy Receipts gives every person in a federated training run a differential-privacy bound that their own device enforces. The device adds the noise, writes a receipt before each upload and stops at the person's cap. Anyone can check the receipts afterwards, and attacks test the bound they state. After a withdrawal, the device tests that its uploads are no longer in the published model. It runs on [Flower](https://flower.ai).

[Run it](#run-it) | [What problem this solves](#what-problem-this-solves) | [Results](#results) | [How it works](docs/how-it-works.md) | [Pilot on a language model](docs/pilot.md)

![How Privacy Receipts works. On a person's device, every round, the shared model trains on the person's records, the update is clipped and gets the device's own noise, and a receipt is written first, which stays in the device's ledger. What is inside the device stays on it. Only the noisy update leaves, with the receipt's number and hash, for the shared model, which the coordinator keeps and publishes after every round. One real receipt, enlarged, holds a hash of the update, the clipping norm, the noise added on the device, the person's privacy loss so far, a hash of the noise seed and the hash of the receipt before it. It never holds the records, the update or the noise. Three things use the receipts. An independent checker matches each update the coordinator holds to a receipt written before it and computes ε again. Attacks guess a yes/no secret about a person from their updates: right 78% of the time for canary people and 66% for real records, where the receipts give a limit of 79%. After a withdrawal the device tests the models with its own noise: z = 4.93 before the removal, 0.99 after.](docs/pipeline.svg)

A receipt records the round, a hash of exactly what is sent, the clipping and the noise, the person's privacy loss ε so far and the hash of the receipt before it. It never holds the records, the update or the noise, and it stays on the device. What leaves is the noisy update, with the receipt's number and hash ([what a receipt is](docs/how-it-works.md#what-a-receipt-is)). The figure shows a real receipt from a demo run.

## Run it

```bash
git clone https://github.com/HISTLab-hevs/twin-privacy-receipts && cd twin-privacy-receipts
make demo            # or: uv run twin-privacy-receipts demo
```

The demo needs only [uv](https://docs.astral.sh/uv/), which fetches Python 3.12 and the locked dependencies itself ([requirements](#requirements)). It runs on synthetic data, on CPU, in about four minutes, in five steps.

1. 256 synthetic people each join from their own simulated device. Before joining, the device shows what the session costs its person and records their consent and cap in its ledger. An auditor plants 128 canary people, and each hides one random yes/no secret in the updates it sends.
2. Six rounds of federated training run on Flower. One person (p03) chose a low cap, so their device stops sending when the next upload would pass it, and another (p05) withdraws consent before round 4. The same run is then repeated without noise, to measure what the noise costs.
3. An independent checker compares the devices' ledgers with what the coordinator received and computes ε again.
4. The attacks try to guess each canary's secret and to tell each real person's record from a stranger's, and their results are set against the bound the receipts state.
5. The coordinator removes p05's uploads, and p05's device checks the published models against its own noise.

The command exits with a non-zero code if any check fails, including an attack that guesses more often than the receipts allow and a removal that leaves a trace the person's device finds. Each run leaves `runs/<name>/` behind, with every device's ledger and the coordinator's files, so `make verify RUN=runs/<name>` can check it again later. [`docs/demo-output.txt`](docs/demo-output.txt) has the whole output of one run.

| Command | What it does | Time |
|---|---|---|
| `make demo` | 256 people, 6 rounds: train, check the receipts, attack, remove one person | about 4 minutes, CPU |
| `make demo-few`, `make demo-small`, `make demo-big`, `make demo-strict`, `make demo-fedgp` | the demo with one thing changed (8 people, a smaller model, a larger model, ε 2 as everyone's cap, FedGP as the aggregation rule) | a few minutes each |
| `make test` | unit tests, the attack tests and one end-to-end run with a tampered ledger | about a minute (`make test-fast`: seconds) |
| `make verify RUN=runs/<name>` | checks a finished run again from its files | seconds |
| `make bench`, `make contexts`, `make audit-sizes` | the tables of [docs/results.md](docs/results.md) | about 2, 3 and 1 hours, CPU |
| `make pilot` | the same tool on an adapter of a language model ([docs/pilot.md](docs/pilot.md)) | 16 GB GPU, about 2 hours per adapter size |

## What problem this solves

A health twin such as [TwinLLM](https://github.com/Opening-Science/twin-llm) keeps a person's data on their own machine, asks for consent before anything learns from it, and records in a hash-chained ledger everything that leaves. Learning from people's own conversations is the step it has not taken. At the commit this repository pins, its training data are synthetic only, "no pipeline reads [a person's own rows] today" (`docs/training-data.md`), and after a withdrawal "a model already trained cannot unlearn" (`docs/runbook.md`). Privacy Receipts is the person's side of that step:

| The problem | What is done about it here | Where to see it |
|---|---|---|
| The conversations must not leave the device | Training is federated. Only an update leaves, clipped and with noise that the device adds itself | [The guarantee](docs/how-it-works.md#the-guarantee) |
| A privacy bound has to be taken on trust | The device states the bound before the person joins. Every upload gets a receipt in the person's own ledger with ε so far, the device stops at the person's cap, and a checker computes ε again from the receipts | "Before joining" and "Verification" in [`make demo`](#run-it) |
| A stated bound may not be the one the code gives | Attacks on planted canary people and on real records are set against the bound each receipt states | [Attacks on canary people](docs/results.md#attacks-on-canary-people) and [on real people's records](docs/results.md#attacks-on-real-peoples-records) |
| A trained model cannot unlearn, and a removal has to be taken on trust | What the uploads revealed stays within the receipts' bound whatever happens later, and the device tests the published models for its own noise, to check that its uploads were taken out | [Removal, checked by each device](docs/results.md#removal-checked-by-each-device) |
| A health twin's model is a language model | The same tool runs on an adapter of a language model, trained on TwinLLM's synthetic conversations | [Pilot](docs/pilot.md) |

Privacy Receipts adds to federated training with differential privacy what the person holds and can check: the record, the test of the record, and the check of a removal. The removal test uses the noise the device adds anyway for its guarantee, so it plants nothing in the person's data and costs no privacy ([how](docs/how-it-works.md#removal-on-withdrawal-checked-by-the-persons-device)).

What remains to be measured is the price for a health twin's language model, where each device holds one person and a handful of conversations: with how many people per round, how many rounds and which adapter size the model learns and the removal test still works. The [pilot](docs/pilot.md) is a first measurement.

## Results

After six uploads a person's receipts say ε 7.81. As a guessing game, this means that anyone who guesses one yes/no fact about that person from everything their device sent is right at most 79.3% of the time, where 50% is knowing nothing. That is the exact limit for Gaussian noise (Dong, Roth and Su, *Journal of the Royal Statistical Society B*, 2022, [doi:10.1111/rssb.12454](https://doi.org/10.1111/rssb.12454)). [What the 79% means](docs/how-it-works.md#what-the-receipts-allow-79-means) has the derivation and the table for one to six uploads.

| What is measured | Result | To compare with |
|---|---|---|
| Attack on canary people, the worst case: secrets guessed right | 80.4% (78.5–82.1%) over 1,920 canaries | 79.3%, the receipts' bound |
| Attack on real people's records: guessed right | 68–70%, over 1,280 people at each of three model sizes | 79.3%, the receipts' bound |
| The same two attacks without noise | 100% | |
| Devices that find their own uploads in the published models | 99.9% | 99.9%, stated before joining |
| Devices that still find them after the removal | 1.3% | 1%, the test's false-alarm rate |
| Usefulness of the model (AUROC) with the devices' noise | 0.69–0.73 | 0.76 without noise |

Every row is for 256 people and six rounds, repeated with fresh noise and pooled. [docs/results.md](docs/results.md) has every table and [`results/`](results/) every run, with the machine, the versions and the settings.

- **The bound is met, and it is not loose.** A canary is the worst case and the attack on it is the best test against Gaussian noise, so it should land on the bound, and it does, at 80.4% with an interval that includes 79.3%. A real person's record gives away less. Without noise both attacks are right every time, so they do find a leak when there is one.
- **A single run varies around these numbers.** One `make demo` has 128 canaries, so the share it prints lies between about 72% and 86%, and above 79% in about half of the runs. The check compares the bound with the attack's interval at 99.9%, not with the share printed.
- **A device can check its own removal when its update is large for the number of devices.** Its test statistic is about √(uploads × numbers per update / devices). With 2,050 numbers and 384 devices nearly every device finds its six uploads, and with 130 numbers one device in five does.
- **The number of people pulls two ways.** The more updates are averaged, the more of the devices' noise cancels, and FedAvg loses 0.17 AUROC to the noise with 8 people and 0.07 with 256. A device's own test goes the other way, from z 38 with 8 people to 7 with 256. What an attacker can tell about a person does not change, since each device's noise is its own.
- **On an adapter of a language model the tool carries over, and the model does not yet learn under the noise.** The same clipping, noise, ledger, checker and removal test run on an adapter of Qwen3-0.6B trained on TwinLLM's synthetic conversations, and the attack and the removal test behave as on the small task. At 256 people the noise takes half to nine tenths of what six rounds learn (loss 1.62 before training, 0.94–1.35 after it without noise, 1.49–1.56 with it). How many people, how many rounds and which adapter size give both a useful model and a removal each person can check is the open question ([pilot](docs/pilot.md)).

## Limitations

[docs/how-it-works.md](docs/how-it-works.md#limitations) has each of these in full.

- **What the attacks cover.** A canary's whole update carries its secret, and the attack on real records holds both candidate records in full. Neither reads a record out of the model with no candidate in hand.
- **The checker checks the bookkeeping.** It cannot see inside a device. The guarantee relies on the device running the published client, and the attack on canaries tests the noise from outside.
- **Removal is a recomputation, not a retraining.** What the others sent in later rounds was trained on models that still held the person's updates. The device's second comparison looks for that trace and did not find one, and whatever a model keeps stays bounded by the person's receipts. The removal is implemented for FedAvg.
- **A device's test speaks about the models the person is given.** It needs the model after every round, and it finds little when the update is small for the number of devices.

## Repository layout

```text
twin_privacy_receipts/   the tool: the same for every task
  privacy.py             accountant, clipping, noise, ledger and caps
  guard.py               Flower client mod: the only path from a device to the network; any ClientApp can use it
  device.py              the person's own settings: cap, delta, consent, noise secret
  strategy.py            the coordinator: a receipt for every reply, FedAvg or FedGP
  verify_run.py          the independent checker: standard library only, recomputes epsilon with its own code
  audit.py               the attacks on canary people and on real people's records
  removal.py             removal on withdrawal, and the test a person's device runs on the published models
  tasks/                 what is trained; the demo's task is diabetes_mlp.py
  cli.py                 the demo: set up the people, run, check, attack, remove, summarise
scenario.toml            the demo's people: caps, withdrawals and canaries, never sent to the coordinator
data/                    synthetic Synthea tables
results/                 every run behind the tables, with machine, versions and settings
docs/                    how it works, the results, the pilot, the figure and the whole output of one demo run
pilot/                   the same tool on an adapter of a language model
tests/, scripts/         the tests; the benchmark, the cohort generator and the figure
```

A new task is one module in `tasks/` with the functions listed in [`tasks/__init__.py`](twin_privacy_receipts/tasks/__init__.py), named by `task` in the run configuration. The guard, the receipts, the coordinator and the checker stay as they are.

## Requirements

[uv](https://docs.astral.sh/uv/) on Linux (x86_64 or aarch64) or macOS 14+ (Apple Silicon). `curl -LsSf https://astral.sh/uv/install.sh | sh` installs it. `make` is optional, since every target is one `uv run` command. On Windows, run it inside [WSL 2](https://learn.microsoft.com/windows/wsl/install) (Ubuntu). Native Windows and Intel Macs are not supported.

## Data and licences

The data are Synthea v4.0.0 synthetic people, made with the same pinned jar as OpenTwin Synthea and TwinLLM. [data/README.md](data/README.md) has their provenance and the intended-use notice, and `make cohort` makes them again. `make demo-fedgp` uses FedGP, our genetic-programming aggregation method (Pacioni, Fernández de Vega and Calvaresi, EvoApplications 2025, [doi:10.1007/978-3-031-90062-4_26](https://doi.org/10.1007/978-3-031-90062-4_26)), as the aggregation rule.

The code is MIT, and the data tables and the results are CC0-1.0. Every file carries an SPDX tag, directly or through [REUSE.toml](REUSE.toml), and `reuse lint` passes.
