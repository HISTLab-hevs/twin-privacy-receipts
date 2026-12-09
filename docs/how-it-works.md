# How Privacy Receipts works

This page has the details behind the [README](../README.md). It covers what a receipt holds, how to read the bound it states, what the device, the checker, the attacks and the removal test do, and what they do not cover. The measurements are in [results.md](results.md) and [pilot.md](pilot.md).

![How Privacy Receipts works. On each device the update is clipped and gets the device's own noise, and a receipt is written first. Only the noisy update leaves. A checker, attacks and the device's own test after a withdrawal use the receipts.](pipeline.svg)

## What a receipt is

Before anything leaves a person's device, the device writes a receipt in the person's own ledger. This is the receipt p05's device wrote before its third upload in a demo run (hashes shortened, ε rounded, and the run's name, the time and the accountant's own numbers left out):

```json
{"kind": "release", "seq": 3, "round": 3,
 "update_sha256": "abed1f09…5e2a26a5",
 "clip_norm": 0.5, "noise_multiplier": 3.0, "noise_added_by": "device",
 "guarantee_relies_on": "only that this device runs the published client; not the coordinator, not the other participants",
 "epsilon_total": 5.17, "delta": 1e-05,
 "noise_commitment": "dd37c0f1…618c6e71",
 "prev": "6a01909a…655c6726", "hash": "0f1b240e…07a9138f"}
```

It records the round, a hash of exactly what is being sent, how it was protected (clipping and noise), where the noise was added and what the guarantee therefore relies on, the person's total privacy loss ε after this upload, a hash of the seed of the noise, and the hash of the previous receipt. It does not hold the records, the update or the noise. Receipts are chained, so a receipt that was edited, removed or added later breaks the chain. The device also writes a receipt when it does not send, for example because the next upload would go past the person's limit or because they withdrew, and when it has checked a removal.

The coordinator keeps, for every update it receives, the number and hash of the receipt that came with it. After the run, an independent checker reads both sides. Every update the coordinator holds must match a receipt written before it was sent, and the receipts must add up to no more than each person's limit. A person does not have to trust the coordinator's word about their privacy. Their receipts show it, and anyone can check them.

## What "the receipts allow 79%" means

A privacy bound is easier to read as a guessing game than as a number ε. Take one yes/no fact about a person, with both answers equally likely before anything is seen, for instance whether the records on their device are theirs or someone else's. An attacker sees everything the device sent and guesses. Knowing nothing, the attacker is right 50% of the time. The receipts give the most that any attacker can reach, whatever they know and however they compute.

The number comes from Gaussian differential privacy (Dong, Roth and Su, *Journal of the Royal Statistical Society B*, 2022, [doi:10.1111/rssb.12454](https://doi.org/10.1111/rssb.12454)). An upload is a clipped update plus Gaussian noise, so telling one version of a person's data from another is at best as easy as telling a standard normal from one shifted by μ, with μ = 2/z for one upload at noise multiplier z. Uploads add up as μ_total = √(Σ μᵢ²). Between two equally likely answers, the best possible guess is then right Φ(μ_total / 2) of the time, where Φ is the standard normal distribution function. With the demo's z = 3:

| Uploads | μ_total | ε (δ = 10⁻⁵) | Any attacker is right at most |
|---|---|---|---|
| 1 | 0.67 | 2.75 | 63.1% |
| 2 | 0.94 | 4.09 | 68.1% |
| 3 | 1.15 | 5.17 | 71.8% |
| 4 | 1.33 | 6.13 | 74.8% |
| 5 | 1.49 | 7.00 | 77.2% |
| 6 | 1.63 | 7.81 | 79.3% |

So "the receipts allow 79%" is Φ(1.63 / 2), for a person who sent all six uploads. ε is the same guarantee in the usual (ε, δ) form, by the conversion of the same paper, and it is the number to compare with other work. Read alone it says less, because an (ε, δ) bound allows a guess to be right up to (e^ε + δ) / (1 + e^ε) of the time (Kairouz, Oh and Viswanath, ICML 2015), which is 99.96% at ε 7.81. The 79% is the exact limit for Gaussian noise, and ε is one point of the same curve.

Two things the number does not say. If one answer was more likely to begin with, the attacker starts above 50%, and the receipts bound what the uploads add to that. And it is a limit, not a prediction. The [attacks](results.md#attacks-on-canary-people) measure how close a real attacker gets, which is at the limit for a canary and 68–70% for a real person's record.

## The guarantee

Each upload clips the whole update to L2 norm C and adds N(0, (zC)²). The guarantee is user-level differential privacy under replacement: for any two versions of one person's data, the probability of anything their device uploads, and so of anything computed from it, changes by at most e^ε plus δ. Participation is visible, so the sensitivity is 2C and one upload is μ = 2/z Gaussian-DP. Uploads compose exactly, μ_total = √(Σ μᵢ²), and also when the device stops at a cap fixed in advance. With z = 3 and δ = 10⁻⁵, the cumulative ε after 1–6 uploads is 2.75, 4.09, 5.17, 6.13, 7.00 and 7.81. The tests check these values against Google's `dp-accounting` PLD accountant.

## What the guard enforces


- **No training past the limit.** Nothing is trained or sent if consent is withdrawn or if the next upload would exceed the cap.
- **Write-ahead ledger.** The release is written to the ledger, and fsync'ed, before the update is handed to the network.
- **Secret noise.** The noise seed is derived from a secret that never leaves the device and from the ledger position, so it never repeats. The ledger keeps only a commitment to each seed.
- **Only the update leaves.** Nothing but the protected update and a ledger anchor (entry number and hash) is sent, with no sample counts, losses, caps or refusal reasons.
- **One-way caps.** Caps can only be lowered, and δ is fixed for the lifetime of a ledger.

## What the checker catches

A ledger that was edited, cut short or rewritten. An update the coordinator received that the device never recorded. A receipt that does not state where the noise was added. A cap that was exceeded. An ε that does not match the noise parameters. Any update received after a person stopped. `tests/test_demo.py` tampers with a ledger and expects the checker to fail.

## What the attacks on canaries test

A canary's device does not train. Every round it sends a secret direction, scaled to the clipping norm, times a secret sign. The guard clips, noises and records it like any update, so the canary has receipts like anyone else. Only the auditor holds the directions and signs ([`audit.py`](../twin_privacy_receipts/audit.py), after Andrew et al., ICLR 2024). The attack guesses each sign from the projection onto its direction, the best test against Gaussian noise. A receipt of μ-Gaussian DP allows at most Φ(μ/2) right guesses of such a secret, whatever the attacker does, which is 79% after six uploads at ε 7.81, where 50% is chance ([what the 79% means](#what-the-receipts-allow-79-means)). The attack is run on the coordinator's view (every update a canary sent) and on the released model, and again on the same run without noise, where it should succeed. The checker reads files and cannot see inside a device. The attack on the coordinator's view tests from outside that the noise the receipts state was really added. `tests/test_audit.py` gives a device half the noise its receipts state and expects the attack to catch it.

## What the attacks on real records test

A canary is the worst case, not a person. The second attack is aimed at each real person's own record ([`audit.py`](../twin_privacy_receipts/audit.py)). The attacker is the coordinator. It holds two full records, the person's own and a stranger's (another participant's), every round's model and every update the person's device sent, and it guesses which of the two records the device holds. Local training can be repeated from the model and the round, so the attacker computes the update each record would give and takes the likelihood ratio, the best test against Gaussian noise. This is the game the receipts are about, this person's data or someone else's in their place, played with real records, so the same bound applies. The demo also reports how far apart the two records' updates really are, in the receipts' own unit μ.

## Removal on withdrawal, checked by the person's device

The coordinator keeps every protected update it received and publishes the model after every round. When a person asks to be removed, it computes every round again without that person's updates and publishes those models instead ([`removal.py`](../twin_privacy_receipts/removal.py)). Nothing is retrained, because a retraining would take new uploads from everyone else, and each upload costs them part of their cap. The person does not have to believe the coordinator. The noise a device added to each upload can be regenerated by that device only, from its key and its ledger, so the device compares the published models with its own noise: z = Σₜ ⟨changeₜ, noiseₜ⟩ / (σ √Σₜ |changeₜ|²), over the rounds in which it uploaded. If the models were computed without anything the device sent, its noise is independent of them and z is one draw from a standard normal, whatever the coordinator did, so a large z has an exact p-value. If its uploads are in the models, z is about √(uploads × numbers per update / devices in the average). That statistic pairs each upload with the round it was averaged in. What later rounds inherited, because the others trained on models that held the upload, would show in how the model moved afterwards, so the device also compares each round's noise with the change from that round to the last model, under the same exact null. Nothing is planted for these tests and they cost no privacy, since the noise is the one the device adds anyway for its guarantee. The coordinator sees only the sum of a clipped update and its noise, where the noise is by far the larger part, so it cannot keep an upload in the average and take its noise out. `tests/test_removal.py` gives a device a model that still holds half of its uploads and expects the test to find them. The device writes the result in its ledger, as a receipt of the removal. Before joining, each device states how often its test would find its uploads, which depends on the size of the update and on the number of devices (see [Results](results.md#removal-checked-by-each-device)).

## Limitations

- **What the attacks cover.** A canary's whole update carries its secret, which is the worst case the receipts must cover. The attack on real records gives the attacker both candidate records in full, the strongest position short of a canary. An attacker who knows less about the person does worse. Neither attack reads a record out of the model with no candidate in hand.
- **The checker checks the bookkeeping.** It cannot see inside a device. Each receipt states what the guarantee relies on: that the device runs the published client, which adds the noise before it writes the receipt. The attack on canaries tests the noise from outside, for the canaries' devices.
- **Noise sampler.** The noise is drawn with NumPy's floating-point Gaussian sampler, seeded from the device secret. A deployed client should use a cryptographically secure, discrete Gaussian sampler, since floating-point sampling can leak (Mironov, CCS 2012).
- **Simulated devices.** The devices run in one process under Flower's simulation engine, and each run folder keeps every device's state, its noise secret included, next to the coordinator's files, so that the run can be checked and attacked afterwards. In a deployment each SuperNode would run on the person's device, started with `--node-config "device-dir=..."`, and the secret would never leave it.
- **Removal is a recomputation, not a retraining.** The coordinator computes every round again without the person's updates. What the others sent in later rounds was trained on models that still held those updates, so a trace could remain. The device's comparison with how the model moved after each of its uploads looks for it, and did not find one in these runs. Exact removal, by retraining without the person, would take new uploads from everyone else, each paid from their cap, and is not implemented. Whatever a model keeps from a withdrawn person stays bounded by the receipts they hold. For p05, three uploads give ε 5.17, so no attacker can tell, more than 72% of the time, a model apart from one trained with someone else's data in p05's place. The removal is implemented for FedAvg, not for FedGP.
- **What a device's test can see.** It speaks about the models the person is given. A coordinator that publishes clean models and keeps another one is not caught. It needs the model after every round to be published, and with the final model alone z is about √(numbers per update / devices). With a small update and many devices it finds little, e.g. with 130 numbers (`make demo-small`) and 384 devices a device finds its own six uploads about one time in five.
- **One small task and one pilot.** The results come from one tabular task, a small MLP and 5 runs per setting on one machine, and from one run per adapter size of the pilot, with one model and one seed. They are indications, not general findings.
