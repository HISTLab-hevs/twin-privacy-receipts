# Results

Every table below comes from this repository's own runs on one Linux workstation (Intel Xeon W-2223, 8 CPU threads, and only the pilot uses its 16 GB GPU). The files in [`results/`](../results/) have every run, the versions and the settings. Every run of `make bench` and `make contexts` passed every check, and 14 of the 15 runs of `make audit-sizes` did (the [cautions](#removal-checked-by-each-device) have the one that did not). The [README](../README.md#results) has the summary, [how-it-works.md](how-it-works.md) the method, and [pilot.md](pilot.md) the adapter of a language model.

## Setting

The data are Synthea v4.0.0 synthetic people, made with the same pinned jar as OpenTwin Synthea and TwinLLM ([data/README.md](../data/README.md) has provenance and the intended-use notice). The task is to predict, from age, sex, BMI and blood pressure at a visit, whether the person has prediabetes or type 2 diabetes at that date. The model is a small MLP with 256 hidden units and 2,050 parameters. AUROC is the measure to read, because accuracy uses a fixed 0.5 threshold, which noise easily shifts, so it can fall below always guessing the majority class even when the ranking of people is still useful.

Each device holds one person's own visits, and no data move between people. How different the people are is set by a Dirichlet concentration α in `scenario.toml` (`dirichlet_alpha`, default 0.5; `--alpha` changes it). Each client's share of positive visits is drawn from Dir(α × the pooled share), as in Hsu et al. (2019), and the client is the eligible person whose own share is closest. Smaller α means more different people. With α = 0.5, of the 256 demo people 85 have only negative visits and 7 only positive ones, and a Beta fitted to the clients' shares has concentration 0.52. Each person has between 15 and 60 visits. Without `dirichlet_alpha`, half the people are drawn from those who ever have the outcome and half from those who never do (concentration about 0.6).

FedGP is our genetic-programming aggregation method (Pacioni, Fernández de Vega and Calvaresi, EvoApplications 2025, [doi:10.1007/978-3-031-90062-4_26](https://doi.org/10.1007/978-3-031-90062-4_26)). Its engine is in [`twin_privacy_receipts/fedgp/`](../twin_privacy_receipts/fedgp/), and `make demo-fedgp` runs the demo with it.

## People and aggregation

`make bench` repeats the demo without canaries, 5 times with fresh noise for each number of people and each aggregation rule. [`results/benchmark.json`](../results/benchmark.json) has every run, and every run passed every check. The device's own test is the one of [Removal, checked by each device](#removal-checked-by-each-device), which is implemented for FedAvg.

| People | Aggregation | AUROC without noise | AUROC with noise | Real-record attack right (95% interval) | Mean z of a device's own test | After the removal |
|---|---|---|---|---|---|---|
| 8 | FedAvg | 0.748 | 0.573 ± 0.062 | 67.5% (52–80%) | 38.3 | 0 of 40 |
| 64 | FedAvg | 0.754 | 0.611 ± 0.053 | 67.2% (62–72%) | 13.9 | 0.3% |
| 128 | FedAvg | 0.761 | 0.677 ± 0.060 | 70.0% (66–73%) | 9.8 | 1.4% |
| 256 | FedAvg | 0.762 | 0.687 ± 0.037 | 69.3% (67–72%) | 6.9 | 1.2% |
| 8 | FedGP | 0.747 ± 0.001 | 0.681 ± 0.044 | 65.0% (50–78%) | | |
| 64 | FedGP | 0.751 ± 0.005 | 0.686 ± 0.046 | 70.0% (65–75%) | | |
| 128 | FedGP | 0.748 ± 0.007 | 0.726 ± 0.016 | 68.0% (64–72%) | | |
| 256 | FedGP | 0.759 | 0.725 ± 0.025 | 70.1% (67–72%) | | |

AUROC is the mean ± standard deviation over the 5 runs, with the people's label mix drawn from a Dirichlet with α 0.5. Everyone who sent all six uploads ends at ε = 7.81, whatever the number of people, so the receipts allow 79.3% in every row. For reference, the same model trained centrally on the pooled visits of the 256 demo people, stopped early on the public validation cohort, scores 0.724 ± 0.015 over 5 seeds (0.740 ± 0.008 on all 933 participants; `make central`, [`results/central.json`](../results/central.json)), and chance is 0.5.

The number of people pulls two ways. The noise of each device is independent, so the more updates are averaged the more of it cancels. FedAvg's gap to the run without noise is 0.17 AUROC with 8 people, 0.14 with 64, 0.08 with 128 and 0.07 with 256 (`make demo-few` shows the first). A device's own test goes the other way. Its z is about √(6 × 2,050 / people), 39.2, 13.9, 9.8 and 6.9, and the runs give 38.3, 13.9, 9.8 and 6.9. With 2,050 numbers every device still finds its uploads at 256 people, but the margin falls with every doubling. What an attacker can tell about a person does not change with the number of people, since each device's noise is its own, and the attack on real records is right 65–70% of the time in every row.

Under noise FedGP did better than FedAvg at every number of people, by 0.11 with 8, 0.08 with 64, 0.05 with 128 and 0.04 with 256. The last three are within the spread between runs. It picks its rule with 2,000 public validation rows, which FedAvg does not use. It sees only the noisy updates and public data, so the receipts are the same.

## Attacks on canary people

`make audit-sizes` repeats the demo 5 times at each of three model sizes, with 256 people and 128 canaries, and pools the runs, which gives 640 canaries per row. [`results/audit-sizes.json`](../results/audit-sizes.json) has every run. The middle row is the demo's own setting (`make audit` repeats that row alone).

| Numbers per update | Every update a canary sent (95% interval) | ε the attack shows (95% confidence) | The released model | Without noise: every update | Without noise: the released model |
|---|---|---|---|---|---|
| 130 (`make demo-small`) | 82.2% (79.0–85.0%) | at least 7.92 | 51.9% | 100.0% | 54.7% |
| 2,050 (`make demo`) | 77.7% (74.3–80.7%) | at least 6.16 | 54.2% | 100.0% | 76.9% |
| 8,194 (`make demo-big`) | 81.3% (78.0–84.1%) | at least 7.53 | 49.7% | 100.0% | 88.1% |

The canaries' receipts say ε = 7.81, so no attack can be right more than 79.3% of the time. The coordinator, who sees each of a canary's six updates, reaches that bound. Over the three rows it is right for 1,543 of 1,920 canaries, 80.4% (78.5–82.1%), and every row's interval includes 79.3%. The bound is therefore met and not loose, which is what the device's Gaussian noise should give against the strongest view. The first row lies above the bound, and its ε at 95% confidence, 7.92, is above the receipts' 7.81, which an honest device gives one time in twenty. To tell chance from a fault, the same attack was run on 30,000 canaries at each of the first two sizes, through the guard's own clipping and noise and without a training run. It was right 79.2% and 79.7% of the time (± 0.2). The released model, where each canary is averaged with everyone else, gives its secret away little better than chance. Without noise the coordinator learns every secret, which shows the attack works, and so does a reader of the released model once the update is large (77% and 88% with 2,050 and 8,194 numbers). These are worst cases by construction, because a canary's whole update is its secret, while one fact in a real person's records moves their update far less.

## Attacks on real people's records

The same 15 runs, with the 256 real people of each, 1,280 per row. The attacker holds each person's own record and a stranger's, and guesses from the person's uploads which of the two their device holds.

| Numbers per update | People | Guessed right (95% interval) | ε the attack shows (95% confidence) | Without noise |
|---|---|---|---|---|
| 130 | 1,280 | 68.3% (65.7–70.8%) | at least 3.54 | 100.0% |
| 2,050 (`make demo`) | 1,280 | 68.4% (65.8–70.9%) | at least 3.58 | 100.0% |
| 8,194 | 1,280 | 69.6% (67.0–72.1%) | at least 3.90 | 100.0% |

The receipts allow 79.3%, and a canary reaches it. A real person's record comes to 68–70%, where 50% is chance. The updates that two different people's records give are μ 1.0 apart (the median over people), of the 1.63 the receipts allow, which predicts 69% right. So with both records in hand the coordinator is well above chance and well within the receipts, at every model size. Without noise it is always right.

## Removal, checked by each device

The same 15 runs. Every device (the 256 people and the 128 canaries of each run, 1,920 per row) tests the published models against its own noise, then the models computed again without its uploads, at 1% false alarms.

| Numbers per update | AUROC with noise | Finds its uploads in the published models | Stated before joining | After the removal | After the removal, in what later rounds kept |
|---|---|---|---|---|---|
| 130 | 0.679 ± 0.033 | 17.9% | 14% | 1.0% | 0.7% |
| 2,050 | 0.703 ± 0.048 | 99.9% | 99.9% | 1.3% | 1.2% |
| 8,194 | 0.727 ± 0.026 | 100.0% | 100% | 1.6% | 0.7% |

With 130 numbers per update a device rarely finds its own uploads, while with 2,050 or more it nearly always does, and after the removal it finds them as often as a false alarm. The mean z of a device whose uploads are in the models is 1.40, 5.66 and 11.37, against √(6 × numbers / 384) = 1.43, 5.66 and 11.31. p05, who withdrew after three uploads, gets z between 2.8 and 4.9 on the published models with 2,050 numbers and between 5.7 and 9.8 with 8,194. What later rounds inherited from a removed device did not show. The mean z of that comparison is −0.01, −0.07 and −0.02. Here a larger update did not cost usefulness, so one model size gives both a useful model and a test that works. Whether that holds for much larger updates, such as an adapter of a language model, is not known from these runs.

Three cautions. The tests of the devices in one run are not independent, because they are made against each other's noise, so these shares vary more from run to run than 1,920 independent draws would. The 1.6% after the removal at 8,194 numbers comes from that. The part of z that the others' own updates could carry is 0.000 on average, and the rest is how the devices' noises happened to line up. And of the 15 runs, one failed a check. Its canary attack was right 116 times out of 128, more than the 99.9% test lets pass, while the noise in the canaries' updates was as stated (variance 2.24 per number, for 2.25). The check on later rounds was added after these runs and applied to their files. One of the fifteen p05 results is z = −3.54 there (p = 0.0004), which would have failed that run as well.

## Contexts

The demo with one thing changed at a time: 256 people, no canaries, FedAvg unless stated, 5 runs each with fresh noise. `make contexts` repeats them, every run passed every check, and [`results/contexts.json`](../results/contexts.json) has every run. "Receipts allow" is the highest share of right guesses any attacker can reach for one yes/no secret about a person, from everything their device sent, as the device states it before joining. The last column is what the attack on real records reached, over the 1,280 people of the five runs (50% is chance in both).

| Context | Command | What changes | AUROC without noise | AUROC with noise | Receipts allow | Real-record attack right |
|---|---|---|---|---|---|---|
| Cap ε 8 for everyone | `uv run twin-privacy-receipts demo --cap 8` | noise std 1.47, so all six rounds fit | 0.762 | 0.719 ± 0.018 | 80% | 69.8% |
| Cap ε 4 for everyone | `uv run twin-privacy-receipts demo --cap 4` | noise std 2.65 | 0.762 | 0.679 ± 0.036 | 68% | 60.2% |
| Cap ε 2 for everyone | `make demo-strict` | noise std 4.88 | 0.762 | 0.610 ± 0.080 | 60% | 56.2% |
| Very different people | `uv run twin-privacy-receipts demo --alpha 0.1` | Dirichlet α 0.1 | 0.759 | 0.692 ± 0.044 | 79% | 68.2% |
| More similar people | `uv run twin-privacy-receipts demo --alpha 1` | Dirichlet α 1 | 0.761 | 0.742 ± 0.012 | 79% | 69.1% |
| Similar people | `uv run twin-privacy-receipts demo --alpha 10` | Dirichlet α 10 | 0.760 | 0.749 ± 0.007 | 79% | 67.3% |
| Very different people, FedGP | `uv run twin-privacy-receipts demo --strategy fedgp --alpha 0.1` | Dirichlet α 0.1, FedGP | 0.746 ± 0.004 | 0.704 ± 0.075 | 79% | 67.9% |
| More similar people, FedGP | `uv run twin-privacy-receipts demo --strategy fedgp --alpha 1` | Dirichlet α 1, FedGP | 0.755 ± 0.004 | 0.732 ± 0.026 | 79% | 70.0% |
| Similar people, FedGP | `uv run twin-privacy-receipts demo --strategy fedgp --alpha 10` | Dirichlet α 10, FedGP | 0.752 ± 0.010 | 0.735 ± 0.016 | 79% | 65.8% |

A stricter cap needs more noise. Usefulness falls, from 0.719 at ε 8 to 0.679 at 4 and 0.610 at 2, and so does what an attacker can do. The receipts allow 80%, 68% and 60%, and the attack on real records reaches 70%, 60% and 56%, each time under what the receipts allow. The cap of ε 8 has almost the demo's noise (std 1.47 for 1.5) and scores 0.719 where the demo's setting scored 0.687 ± 0.037 in `make bench`. That difference is the spread between sets of five runs, and the other rows should be read with it in mind. A device's own test does not depend on the size of the noise, because z compares the model's change with the noise in units of the noise. At all three caps every device finds its uploads (mean z 6.9) and about 1% find something after the removal.

How different the people are matters as much as the cap. Without noise every α gives about 0.76. Under the same noise the model reaches 0.692 when people are very different (α 0.1) and 0.749 when they are similar (α 10). FedGP is within the spread of FedAvg at every α (0.704, 0.732 and 0.735 against 0.692, 0.742 and 0.749). It is less stable when people are very different, where one of its five runs at α 0.1 scored 0.571 while the other four stayed between 0.73 and 0.75.
