# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.6", "transformers>=4.51", "numpy>=2", "scipy>=1.14"]
# ///
"""Pilot: the same receipts, checker, attack and removal test on a small adapter of a language
model, trained on TwinLLM's synthetic training conversations.

One synthetic person is one device. The device holds the person's conversations, trains a small
adapter on them (r x r matrices between frozen singular vectors of the attention projections,
as in LoRA-XS), and sends the change through the same clipping, noise and ledger as the demo.
The run folder has the demo's layout, so verify_run.py and removal.py read it unchanged.

It needs a GPU and is not part of "make demo".

    uv run pilot/adapter_pilot.py --data <folder with TwinLLM's conversations> --rank 6
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin_privacy_receipts import removal  # noqa: E402
from twin_privacy_receipts.audit import guesses  # noqa: E402
from twin_privacy_receipts.device import Device, Preferences, pid_for  # noqa: E402
from twin_privacy_receipts.privacy import (  # noqa: E402
    best_guess, clip_and_noise, compose, epsilon_for_delta, noise_seed, release_mu, update_digest)

START, END = "<|im_start|>assistant\n", "<|im_end|>"


# ---------------------------------------------------------------------------
# Data: TwinLLM's conversations, one synthetic person per device
# ---------------------------------------------------------------------------
def _lines(path: Path):
    """Yields the records of a JSON-lines file, gzipped or not."""
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        for line in f:
            yield json.loads(line)


def load_people(data: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    """Reads TwinLLM's conversations and groups them by person.

    Args:
        data: The folder with "<cohort>.jsonl", ".meta.jsonl" and ".manifest.json" (the
            ".jsonl" files may be gzipped).

    Returns:
        {person's reference: that person's conversations, each with its "messages" and its
        question "family"}, and the tool list the chat request carries.
    """
    manifest = next(iter(sorted(data.glob("*.manifest.json"))))
    stem = manifest.name[: -len(".manifest.json")]
    conv = next(p for p in (data / f"{stem}.jsonl", data / f"{stem}.jsonl.gz") if p.exists())
    meta = next(p for p in (data / f"{stem}.meta.jsonl", data / f"{stem}.meta.jsonl.gz") if p.exists())
    # The generator writes one person at a time, starting with a latest_value conversation that
    # carries the person's reference. A question that names a reference that is no one's record
    # ("#17", another cohort's id, none) is filed under that reference: it belongs to the person
    # whose block it is in.
    cohort = {str(m["subject_ref"]) for m in _lines(meta) if m["family"] == "latest_value"}
    people: dict[str, list[dict]] = {}
    current = None
    for rec, m in zip(_lines(conv), _lines(meta), strict=True):
        current = str(m["subject_ref"]) if str(m["subject_ref"]) in cohort else current
        people.setdefault(current, []).append({"messages": rec["messages"], "family": m["family"]})
    return people, json.loads(manifest.read_text())["tools"]


def encode(tok, conv: dict, tools: list[dict]) -> dict:
    """Renders one conversation with the model's chat template and tokenises it.

    Args:
        tok: The model's tokenizer.
        conv: One conversation of "load_people".
        tools: The tool list the chat request carries.

    Returns:
        A dict with "ids" (the token ids), "own" (which tokens the assistant wrote; the loss is
        on those), "act" (the tokens of the assistant's first action: up to the name of the
        first tool it calls, or its first token if it calls none), "calls_tool" and "family".
    """
    text = tok.apply_chat_template(conv["messages"], tools=tools, tokenize=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    spans = []
    for m in re.finditer(re.escape(START), text):
        spans.append((m.end(), text.index(END, m.end()) + len(END)))
    first = re.match(r'\s*<tool_call>\s*\{"name": "[^"]+"', text[spans[0][0]:])
    first_end = spans[0][0] + (first.end() if first else 1)
    ids = enc["input_ids"]
    own = np.zeros(len(ids), bool)
    act = np.zeros(len(ids), bool)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        own[i] = any(s <= a and b <= e for s, e in spans)
        act[i] = own[i] and a < first_end and a >= spans[0][0]
    return {"ids": np.array(ids, dtype=np.int64), "own": own, "act": act, "calls_tool": bool(first), "family": conv["family"]}


# ---------------------------------------------------------------------------
# The adapter: r x r numbers per projection, between frozen singular vectors
# ---------------------------------------------------------------------------
class Small(torch.nn.Module):
    """W x + U_r S_r R V_r^T x, with W, U, S, V frozen and only R trained (R = 0 at the start).

    U_r, S_r and V_r are the top "rank" singular vectors and values of W, as in LoRA-XS.
    """

    def __init__(self, base: torch.nn.Linear, rank: int, holder: dict, k: int):
        """Wraps one projection.

        Args:
            base: The frozen projection W.
            rank: r; R is r x r.
            holder: The dict whose "theta" holds every projection's R, shared by all of them.
            k: This projection's index in "theta".
        """
        super().__init__()
        self.base, self.holder, self.k = base, holder, k
        u, s, vh = torch.linalg.svd(base.weight.detach().float(), full_matrices=False)
        self.register_buffer("out", (u[:, :rank] * s[:rank]).contiguous().to(base.weight.dtype))
        self.register_buffer("inp", vh[:rank].contiguous().to(base.weight.dtype))

    def forward(self, x):
        r = self.holder["theta"][self.k]
        return self.base(x) + F.linear(F.linear(F.linear(x, self.inp.to(x.dtype)), r.to(x.dtype)), self.out.to(x.dtype))


class Twin:
    """The frozen language model with the adapter, and what a device and a scorer do with it.

    Every conversation starts with the same system prompt and tool list, about 95% of its
    tokens. They are read once with the round's model, and each conversation's own part is
    run on top of that. Scoring is exact this way. A device's gradient is taken through the
    conversation's own part only, not through the shared prompt: an approximation, without
    which one conversation does not fit in the memory of a 16 GB GPU.

    A model is passed around as a flat float64 vector of the adapter's numbers, in the units
    "rescale" sets.

    Attributes:
        tok: The tokenizer.
        model: The frozen language model, with every target projection wrapped in "Small".
        numbers: The number of trained values: projections * rank^2.
        batch: Conversations per backward pass.
        shared: The number of tokens every conversation starts with.
        scale: The unit of every number of the adapter (see "rescale").
    """

    def __init__(self, name: str, rank: int, targets: list[str], batch: int):
        """Loads the model on the GPU and wraps its projections.

        Args:
            name: The Hugging Face model id.
            rank: The adapter's rank.
            targets: The attention projections to adapt in every layer, e.g. "q_proj".
            batch: Conversations per backward pass.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.holder: dict = {}
        k = 0
        for layer in self.model.model.layers:
            for t in targets:
                setattr(layer.self_attn, t, Small(getattr(layer.self_attn, t), rank, self.holder, k))
                k += 1
        self.holder["theta"] = torch.zeros(k, rank, rank, device="cuda", requires_grad=True)
        self.numbers, self.batch = k * rank * rank, batch
        self.tool_call = self.tok.convert_tokens_to_ids("<tool_call>")
        self.shared, self.read_at, self.prompt = 0, None, None
        self.scale = torch.ones_like(self.holder["theta"])  # see rescale()

    def share_prompt(self, convs: list[dict]) -> None:
        """Finds the tokens every conversation starts with; none of them is the assistant's.

        Args:
            convs: Every encoded conversation that will be used.
        """
        first = convs[0]["ids"]
        n = min(len(c["ids"]) for c in convs)
        same = np.all(np.stack([c["ids"][:n] for c in convs]) == first[:n], axis=0)
        self.shared = int(n if same.all() else np.argmin(same))
        assert self.shared > 0 and not any(c["own"][: self.shared + 1].any() for c in convs)
        self.prompt_ids = torch.from_numpy(first[: self.shared]).cuda()
        self.read_at = None

    def rescale(self, convs: list[dict], damping: float = 0.01) -> dict:
        """Chooses the unit of every number of the adapter from public conversations.

        Done once, before training. The unit is 1 / sqrt(mean squared gradient + damping), a
        diagonal Fisher estimate, normalised so that the mean squared unit is 1. Devices and
        coordinator work in these units. The device's noise has the same size on every number,
        and in these units a step of that size costs about the same loss on each of them.

        Args:
            convs: Public conversations; each one's gradient at the initial model is used.
            damping: Added to the mean squared gradient, as a share of its mean over the
                numbers, so that a number with almost no gradient does not get a huge unit.

        Returns:
            A dict with the number of "conversations", the "damping" and
            "largest_over_smallest_unit".
        """
        zero = np.zeros(self.numbers)
        self.scale.fill_(1.0)
        fisher = np.mean([self.update(zero, [c], 1, 1.0) ** 2 for c in convs], axis=0)
        scale = 1.0 / np.sqrt(fisher + damping * fisher.mean())
        scale /= math.sqrt(float(np.mean(scale ** 2)))
        self.scale.copy_(torch.as_tensor(scale, dtype=torch.float32, device="cuda").view_as(self.scale))
        self.read_at = None
        return {"conversations": len(convs), "damping": damping, "largest_over_smallest_unit": float(scale.max() / scale.min())}

    def set(self, flat: np.ndarray) -> None:
        """Loads a model, and reads the shared prompt with it unless it is the one last read."""
        with torch.no_grad():
            self.holder["theta"].copy_(torch.as_tensor(flat, dtype=torch.float32, device="cuda")
                                       .view_as(self.holder["theta"]) * self.scale)
        if self.read_at is None or not np.array_equal(self.read_at, flat):  # read the prompt with this model
            with torch.no_grad():
                self.prompt = self.model.model(input_ids=self.prompt_ids[None], use_cache=True).past_key_values
            self.read_at = np.array(flat, copy=True)

    def get(self) -> np.ndarray:
        """The adapter as it is now, as a flat float64 vector in the rescaled units."""
        return (self.holder["theta"].detach() / self.scale).double().flatten().cpu().numpy()

    def _after_prompt(self, n: int):
        """The prompt as the model has read it, for n conversations at once (shared, not copied)."""
        past = copy.copy(self.prompt)
        past.layers = []
        for layer in self.prompt.layers:
            mine = copy.copy(layer)
            mine.keys, mine.values = layer.keys.expand(n, -1, -1, -1), layer.values.expand(n, -1, -1, -1)
            past.layers.append(mine)
        return past

    def _logits(self, convs: list[dict], whole: bool = False):
        """Logits at the positions that predict a token the assistant wrote.

        Args:
            convs: The encoded conversations of one batch.
            whole: If True, runs each conversation from its first token, prompt included,
                instead of on top of the prompt already read.

        Returns:
            A tuple (logits, targets, which, act) with one entry per predicted token: the
            logits, the token the assistant wrote, the index of its conversation in "convs",
            and whether it belongs to the assistant's first action.
        """
        p = 0 if whole else self.shared
        n = max(len(c["ids"]) for c in convs) - p
        ids = torch.full((len(convs), n), self.tok.pad_token_id or 0, dtype=torch.long)
        own = torch.zeros((len(convs), n), dtype=torch.bool)
        act = torch.zeros((len(convs), n), dtype=torch.bool)
        for i, c in enumerate(convs):
            ids[i, : len(c["ids"]) - p] = torch.from_numpy(c["ids"][p:])
            own[i, : len(c["ids"]) - p] = torch.from_numpy(c["own"][p:])
            act[i, : len(c["ids"]) - p] = torch.from_numpy(c["act"][p:])
        ids, own, act = ids.cuda(), own.cuda()[:, 1:], act.cuda()[:, 1:]
        # No padding mask: the padding is on the right and attention is causal, so it changes nothing before it.
        hidden = self.model.model(input_ids=ids, past_key_values=None if whole else self._after_prompt(len(convs))
                                  ).last_hidden_state
        logits = self.model.lm_head(hidden[:, :-1][own])
        which = torch.arange(len(convs), device="cuda")[:, None].expand(-1, n - 1)[own]
        return logits.float(), ids[:, 1:][own], which, act[own]

    def _loss(self, convs: list[dict]) -> torch.Tensor:
        """Sum over these conversations of each one's mean loss on the assistant's tokens.

        The caller divides by the number of conversations, over all the batches.
        """
        logits, target, which, _ = self._logits(convs)
        each = F.cross_entropy(logits, target, reduction="none")
        sums = torch.zeros(len(convs), device="cuda").index_add_(0, which, each)
        counts = torch.zeros(len(convs), device="cuda").index_add_(0, which, torch.ones_like(each))
        return (sums / counts).sum()

    def update(self, start: np.ndarray, convs: list[dict], steps: int, lr: float) -> np.ndarray:
        """What a device computes: a few steps of gradient descent from the round's model.

        Args:
            start: The round's model.
            convs: The person's conversations of this round (see "this_round").
            steps: The number of full-batch gradient steps.
            lr: The learning rate, in the rescaled units.

        Returns:
            The change of the model, before clipping and noise.
        """
        self.set(start)  # the prompt is read with the round's model, once for all devices
        theta = self.holder["theta"]
        for _ in range(steps):
            theta.grad = None
            for i in range(0, len(convs), self.batch):
                (self._loss(convs[i:i + self.batch]) / len(convs)).backward()
            with torch.no_grad():
                theta -= lr * self.scale ** 2 * theta.grad  # a plain gradient step in the rescaled units
        return self.get() - np.asarray(start, np.float64)

    @torch.no_grad()
    def score(self, flat: np.ndarray, convs: list[dict]) -> dict:
        """Scores a model on conversations.

        Args:
            flat: The model.
            convs: The encoded conversations.

        Returns:
            A dict with "loss" (the mean over conversations of the mean loss on the assistant's
            tokens), "token_accuracy" (the share of those tokens predicted) and "first_action"
            (how often the first action is right: the name of the first tool called, or
            answering without a tool).
        """
        self.set(flat)
        loss, tokens, right, action = 0.0, 0, 0, 0
        order = sorted(range(len(convs)), key=lambda i: len(convs[i]["ids"]))
        for i in range(0, len(order), 4):
            chunk = [convs[j] for j in order[i:i + 4]]
            logits, target, which, act = self._logits(chunk)
            each = F.cross_entropy(logits, target, reduction="none")
            hit = logits.argmax(-1) == target
            for j, c in enumerate(chunk):
                mine = which == j
                loss += float(each[mine].mean())
                tokens += int(mine.sum())
                right += int(hit[mine].sum())
                first = mine & act
                if c["calls_tool"]:
                    action += bool(hit[first].all())
                else:
                    action += bool(logits[first][0].argmax() != self.tool_call)
        return {"loss": loss / len(convs), "token_accuracy": right / tokens, "first_action": action / len(convs)}


# ---------------------------------------------------------------------------
# Federated training, with the demo's guard, ledger and coordinator files
# ---------------------------------------------------------------------------
def this_round(convs: list[dict], rnd: int, k: int) -> list[dict]:
    """The conversations a device trains on in a round: the next k of its own, in turn.

    Args:
        convs: The person's conversations.
        rnd: The round, from 1.
        k: Conversations per round; 0 for all of them.

    Returns:
        k conversations, wrapping around at the end of the list; all of them when k is 0 or
        the person has no more than k.
    """
    if not k or k >= len(convs):
        return convs
    return [convs[((rnd - 1) * k + j) % len(convs)] for j in range(k)]


def clipped(update: np.ndarray, clip: float) -> np.ndarray:
    """The update scaled down to L2 norm "clip" if it is longer, as "clip_and_noise" does."""
    n = float(np.linalg.norm(update))
    return update * min(1.0, clip / n) if n > 0 else update


def federate(twin: Twin, devices: dict[str, Device], data: dict[str, list[dict]], run_dir: Path, label: str,
             cfg: dict, server_lr: float, public: list[dict]) -> tuple[np.ndarray, dict]:
    """Plays the devices and the coordinator for one run, writing the demo's files.

    Args:
        twin: The model and adapter.
        devices: {participant id: device}.
        data: {participant id: that person's encoded conversations}.
        run_dir: The run's folder; the coordinator's files go under "coordinator/".
        label: The run's label, written to the ledgers.
        cfg: The run's settings.
        server_lr: The server learning rate.
        public: Public conversations, to score the model after every round.

    Returns:
        The models, one row each (the initial one, then after every round), and a dict with
        "clean" ({(participant, round): the clipped update before noise}, for the auditor, who
        could compute them again from the record and the round's model), "public_per_round"
        and "updates_at_the_clipping_norm" (the share of raw updates whose norm reached C).
    """
    coord = run_dir / "coordinator"
    (coord / "view").mkdir(parents=True)
    z, clip, rounds = cfg["noise-multiplier"], cfg["clip-norm"], cfg["rounds"]
    models, clean, history, at_norm = [np.zeros(twin.numbers)], {}, [], 0
    with (coord / "receipts.jsonl").open("a") as receipts:
        def receipt(**fields):
            """Appends one receipt to the coordinator's file."""
            receipts.write(json.dumps(fields, sort_keys=True) + "\n")

        for rnd in range(1, rounds + 1):
            got, declined = {}, []
            for pid, device in devices.items():
                prefs, budget = device.prefs, device.budget
                # The guard's steps, as in guard.py: consent and cap before any training, ...
                if prefs.withdraw_before_round is not None and rnd >= prefs.withdraw_before_round \
                        and not budget.withdrawn:
                    budget.withdraw(note=f"pilot scenario: withdrawn before round {prefs.withdraw_before_round}")
                decision = budget.check(z)
                if not decision.allowed:
                    budget.record_decline(run_id=label, round_=rnd, decision=decision)
                    receipt(round=rnd, participant=pid, kind="declined")
                    declined.append(pid)
                    continue
                raw = twin.update(models[-1], this_round(data[pid], rnd, cfg["per-round"]),
                                  cfg["local-steps"], cfg["local-lr"])
                at_norm += float(np.linalg.norm(raw)) >= clip
                update = clipped(raw, clip)
                clean[(pid, rnd)] = update
                # ... then the noise, from the device secret and the next ledger position, ...
                seed = None
                if prefs.add_noise:
                    seed = noise_seed(device.secret, "release", len(device.ledger.entries()))
                    sent, _ = clip_and_noise([update], clip, z, seed)
                else:
                    sent = [update.astype(np.float32)]
                # ... and the receipt, written before the update leaves.
                entry = budget.record_release(run_id=label, round_=rnd, clip_norm=clip, noise_multiplier=z,
                                              digest=update_digest(sent), seed=seed, protected=prefs.add_noise)
                receipt(round=rnd, participant=pid, kind="update", sha256=update_digest(sent),
                        ledger_seq=int(entry["seq"]), ledger_hash=str(entry["hash"]))
                got[pid] = sent[0]
            np.savez(coord / "view" / f"round-{rnd:02d}.npz", pids=np.array(list(got)), updates=np.stack(list(got.values())))
            models.append(models[-1] + server_lr * np.mean(list(got.values()), axis=0, dtype=np.float64))
            history.append(twin.score(models[-1], public))
            print(f"  Round {rnd}  coordinator received {len(got)}/{len(devices)} updates"
                  + (f"; nothing from {', '.join(sorted(declined))}" if declined else "")
                  + f"   loss on public people {history[-1]['loss']:.3f}", flush=True)
    models = np.stack(models)
    np.savez(coord / "models.npz", initial=models[0], rounds=models[1:], final=models[-1])
    return models, {"clean": clean, "public_per_round": history, "updates_at_the_clipping_norm": at_norm / len(clean)}


def rehearse(twin: Twin, people: list[list[dict]], scoring: list[dict], cfg: dict, n_devices: int, noisy: bool,
             seed: int) -> tuple[float, list[dict]]:
    """Chooses the server learning rate before training, from public people only.

    The public people play the devices, and the noise that "n_devices" would leave in the
    average (std z * C / sqrt(n_devices)) is added to theirs. Powers of two from 2^-6 to 2^6
    are scored after one round; the best, half and a quarter of it are then run for all the
    rounds, and the one with the lowest loss is kept (0 if none beats the untrained model).

    Args:
        twin: The model and adapter.
        people: The public people who play the devices, each a list of conversations.
        scoring: Other public conversations, on which the loss is measured.
        cfg: The run's settings.
        n_devices: The number of devices of the real run.
        noisy: Whether the real run adds noise.
        seed: The seed of the rehearsal's noise.

    Returns:
        The server learning rate, and every setting tried with its loss.
    """
    rng = np.random.default_rng(seed)
    z, clip = cfg["noise-multiplier"], cfg["clip-norm"]
    sigma = z * clip / math.sqrt(n_devices) if noisy else 0.0

    def average(model, rnd):
        """The mean clipped update of the public people in a round, with the average's noise."""
        mean = np.mean([clipped(twin.update(model, this_round(convs, rnd, cfg["per-round"]), cfg["local-steps"],
                                            cfg["local-lr"]), clip) for convs in people], axis=0)
        return mean + rng.normal(0.0, sigma, mean.shape) if noisy else mean

    first = average(np.zeros(twin.numbers), 1)
    tried = [{"server_lr": 0.0, "rounds": 0, **twin.score(np.zeros(twin.numbers), scoring)}]
    one = []
    for k in range(-6, 7):
        one.append((twin.score((2.0 ** k) * first, scoring)["loss"], 2.0 ** k))
        tried.append({"server_lr": one[-1][1], "rounds": 1, "loss": one[-1][0]})
    best_first = min(one)[1]
    best = (tried[0]["loss"], 0.0)
    for lr in (best_first / 4, best_first / 2, best_first):
        model = lr * first
        for rnd in range(2, cfg["rounds"] + 1):
            model = model + lr * average(model, rnd)
        loss = twin.score(model, scoring)["loss"]
        tried.append({"server_lr": lr, "rounds": cfg["rounds"], "loss": loss})
        best = min(best, (loss, lr))
    return best[1], tried


# ---------------------------------------------------------------------------
# The attack on real people's records (see audit.py): the person's record, or a stranger's?
# ---------------------------------------------------------------------------
def record_attack(twin: Twin, run_dir: Path, devices: dict[str, Device], data: dict[str, list[dict]],
                  models: np.ndarray, clean: dict, cfg: dict, noisy: bool) -> dict:
    """For every person: their own conversations or a stranger's? As "audit.record_attack".

    Args:
        twin: The model and adapter.
        run_dir: The run's folder, with the coordinator's view.
        devices: {participant id: device}.
        data: {participant id: that person's encoded conversations}.
        models: The models, one row each: the initial one, then after every round.
        clean: The clipped updates before noise that "federate" kept; missing ones are computed
            and added.
        cfg: The run's settings.
        noisy: Whether the devices added noise.

    Returns:
        The result of "audit.guesses" (unit "people") with "receipts" and, with noise,
        "mu_between_the_two_records" and "share_right_expected".
    """
    pids = sorted(devices)
    order = np.random.default_rng(cfg["seed"]).permutation(len(pids))
    stranger = {pids[i]: pids[order[(np.where(order == i)[0][0] + 1) % len(pids)]] for i in range(len(pids))}
    z, clip = cfg["noise-multiplier"], cfg["clip-norm"]

    def would_send(pid: str, rnd: int) -> np.ndarray:
        """The clipped update this person's conversations give in this round, before the noise."""
        if (pid, rnd) not in clean:  # the stranger had stopped by then: the attacker computes it
            clean[(pid, rnd)] = clipped(twin.update(models[rnd - 1], this_round(data[pid], rnd, cfg["per-round"]),
                                                    cfg["local-steps"], cfg["local-lr"]), clip)
        return clean[(pid, rnd)]

    score, gap = {p: 0.0 for p in pids}, {p: 0.0 for p in pids}
    for path in sorted((run_dir / "coordinator" / "view").glob("round-*.npz")):
        rnd = int(path.stem.split("-")[1])
        view = np.load(path)
        for pid, row in zip(view["pids"], view["updates"]):
            pid = str(pid)
            own, other = would_send(pid, rnd), would_send(stranger[pid], rnd)
            score[pid] += float(row.astype(np.float64) @ (own - other)) - float(own @ own - other @ other) / 2
            gap[pid] += float((own - other) @ (own - other))
    delta = devices[pids[0]].budget.delta
    mus = [d.budget.mu_spent() for d in devices.values()]
    out = guesses(np.array([score[p] for p in pids]), np.ones(len(pids)), delta, unit="people")
    out["receipts"] = {"mu": max(mus), "epsilon": max(d.budget.epsilon_spent() for d in devices.values()),
                       "share_right_at_most": best_guess(max(mus))}
    if noisy:
        from scipy.stats import norm
        real = np.sqrt(np.array([gap[p] for p in pids])) / (z * clip)
        out["mu_between_the_two_records"] = {"median": float(np.median(real)), "p05": float(np.percentile(real, 5)),
                                             "p95": float(np.percentile(real, 95))}
        out["share_right_expected"] = float(np.mean(norm.cdf(real / 2)))
    return out


# ---------------------------------------------------------------------------
def main() -> int:
    """Runs the pilot at one adapter size, with noise and without, and writes its summary.

    Returns:
        The exit code: 0 if the checker, the attack's bound and the removal test all passed.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="folder with <cohort>.jsonl, .meta.jsonl and .manifest.json")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--rank", type=int, default=6, help="the adapter has rank^2 numbers per projection")
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    ap.add_argument("--people", type=int, default=256, help="devices, one synthetic person each")
    ap.add_argument("--public", type=int, default=32, help="public people: 8 rehearse the learning rate, the others score it")
    ap.add_argument("--held-out", type=int, default=128, help="people the result is scored on")
    ap.add_argument("--per-round", type=int, default=2,
                    help="conversations a device trains on in a round, taking its own in turn (0: all of them)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--noise-multiplier", type=float, default=3.0)
    ap.add_argument("--clip-norm", type=float, default=0.5)
    ap.add_argument("--cap", type=float, default=8.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--local-steps", type=int, default=1)
    ap.add_argument("--local-lr", type=float, default=100.0,
                    help="at the default every update reaches the clipping norm: a device sends its gradient's direction")
    ap.add_argument("--server-lr", type=float, nargs=2, metavar=("WITH_NOISE", "WITHOUT"), default=None,
                    help="skip the rehearsal and use these server learning rates")
    ap.add_argument("--batch", type=int, default=1, help="conversations per backward pass")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    args = ap.parse_args()
    t0 = time.time()
    cfg = {"rounds": args.rounds, "noise-multiplier": args.noise_multiplier, "clip-norm": args.clip_norm,
           "local-steps": args.local_steps, "local-lr": args.local_lr, "per-round": args.per_round, "seed": args.seed}

    by_person, tools = load_people(args.data)
    names = sorted(by_person)
    np.random.default_rng(args.seed).shuffle(names)
    need = args.people + args.public + args.held_out
    if len(names) < need:
        raise SystemExit(f"{len(names)} people in {args.data}, {need} needed")
    twin = Twin(args.model, args.rank, args.targets, args.batch)
    enc = {n: [encode(twin.tok, c, tools) for c in by_person[n]] for n in names[:need]}
    twin.share_prompt([c for n in enc for c in enc[n]])
    joined, public, held = names[: args.people], names[args.people: args.people + args.public], names[args.people + args.public: need]
    rehearsal = [enc[n] for n in public[:8]]
    scoring = [c for n in public[8:] for c in enc[n]][:96]
    test = [c for n in held for c in enc[n]]
    lengths = [len(c["ids"]) for n in joined for c in enc[n]]
    print(f"{args.model} with an adapter of {twin.numbers:,} numbers (rank {args.rank} on {', '.join(args.targets)})")
    print(f"{args.people} people join, {sum(len(enc[n]) for n in joined)} conversations of {int(np.median(lengths)):,} tokens "
          f"(median), of which the first {twin.shared:,} are the system prompt and tool list they all share")
    print(f"{args.public} public people set the server learning rate; the result is scored on {args.held_out} held-out "
          f"people, {len(test)} conversations")
    zero = np.zeros(twin.numbers)
    base = twin.score(zero, test)
    print(f"Before training, on held-out people: loss {base['loss']:.3f}, tokens right {100 * base['token_accuracy']:.1f}%, "
          f"first action right {100 * base['first_action']:.1f}%")

    tolerance = {}
    rng = np.random.default_rng(args.seed)
    draws = {s: [rng.normal(0.0, s, twin.numbers) for _ in range(2)] for s in (0.1, 0.3, 1.0)}
    for units in ("plain", "rescaled"):
        if units == "rescaled":
            scaled = twin.rescale([c for convs in rehearsal for c in convs])
        tolerance[units] = {str(s): float(np.mean([twin.score(x, scoring[:48])["loss"] for x in xs])) for s, xs in draws.items()}
    print(f"\nUnits of the adapter's numbers, from {scaled['conversations']} public conversations (largest unit "
          f"{scaled['largest_over_smallest_unit']:.0f} times the smallest)")
    for units, row in tolerance.items():
        print(f"  loss on public people with noise of std 0.1, 0.3, 1 on every number, {units} units: "
              + ", ".join(f"{v:.2f}" for v in row.values()))

    mu_all = compose([release_mu(args.noise_multiplier)] * args.rounds)
    stated = removal.power(args.rounds, twin.numbers, args.people, args.noise_multiplier)
    print(f"\nBefore joining: {args.rounds} uploads cost epsilon {epsilon_for_delta(mu_all, args.delta):.2f} "
          f"(best guess of one yes/no secret {100 * best_guess(mu_all):.0f}%); with {twin.numbers:,} numbers per update "
          f"and {args.people} devices, a device finds its own uploads {removal.share(stated)} of the time")

    if args.server_lr:
        lr_noise, lr_plain, tried = args.server_lr[0], args.server_lr[1], {}
    else:
        print("\nRehearsal on public people (the server learning rate is fixed before training)", flush=True)
        lr_noise, tried_noise = rehearse(twin, rehearsal, scoring, cfg, args.people, True, args.seed)
        lr_plain, tried_plain = rehearse(twin, rehearsal, scoring, cfg, args.people, False, args.seed)
        tried = {"with_noise": tried_noise, "without_noise": tried_plain}
        print(f"  server learning rate {lr_noise:g} with noise, {lr_plain:g} without")

    label = time.strftime("%Y%m%d-%H%M%S") + f"-adapter-n{args.people}-d{twin.numbers}"
    run_dir = args.out / label
    summary = {"model": args.model, "numbers_per_update": twin.numbers, "rank": args.rank, "targets": args.targets,
               "people": args.people, "conversations": sum(len(enc[n]) for n in joined), "held_out_people": args.held_out,
               "held_out_conversations": len(test), "settings": cfg, "before_training": base, "rehearsal": tried,
               "stated_power": stated, "shared_prompt_tokens": twin.shared, "units": scaled, "noise_tolerance": tolerance,
               "conditions": {"gpu": torch.cuda.get_device_name(0), "python": sys.version.split()[0], "torch": torch.__version__,
                              "transformers": __import__("transformers").__version__, "date": time.strftime("%Y-%m-%d")}}
    results = {}
    for noisy, server_lr, where in ((True, lr_noise, run_dir), (False, lr_plain, run_dir / "baseline")):
        state = where / "devices"
        devices, data = {}, {}
        for i, person in enumerate(joined):
            pid = pid_for(i)
            prefs = Preferences(pid=pid, person=person, cap_epsilon=5.0 if pid == "p03" else args.cap, delta=args.delta,
                                add_noise=noisy, withdraw_before_round=4 if pid == "p05" else None)
            devices[pid] = Device.create(state / pid, prefs, purpose="federated training of the pilot adapter")
            data[pid] = enc[person]
        run_label = label if noisy else label + "-baseline"
        (where / "run.json").write_text(json.dumps({
            "state_dir": str(state), "run_label": run_label, "rounds": args.rounds, "strategy": "fedavg",
            "participants": args.people, "noise_multiplier": args.noise_multiplier,
            "config": dict(cfg, **{"server-learning-rate": server_lr, "task": "twin adapter pilot"})}, indent=2) + "\n")
        print(f"\nFederated training {'with' if noisy else 'without'} noise: {args.people} people, {args.rounds} rounds, "
              f"server learning rate {server_lr:g}", flush=True)
        models, kept = federate(twin, devices, data, where, run_label, cfg, server_lr, scoring)
        scored = twin.score(models[-1], test)
        (where / "coordinator" / "result.json").write_text(json.dumps({
            "strategy": "fedavg", "noise": "device" if noisy else "none", "rounds": args.rounds,
            "participants": args.people, "validation_per_round": kept["public_per_round"], "test": scored}, indent=2) + "\n")
        print(f"  on held-out people: loss {scored['loss']:.3f}, tokens right {100 * scored['token_accuracy']:.1f}%, "
              f"first action right {100 * scored['first_action']:.1f}%")
        attack = record_attack(twin, where, devices, data, models, kept["clean"], cfg, noisy)
        results[noisy] = {"server_lr": server_lr, "test": scored, "public_per_round": kept["public_per_round"],
                          "updates_at_the_clipping_norm": kept["updates_at_the_clipping_norm"], "own_record": attack}

    print("\nVerification (standard library only, reading files)", flush=True)
    checked = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "twin_privacy_receipts" / "verify_run.py"), str(run_dir)])
    ok = checked.returncode == 0

    a, b = results[True]["own_record"], results[False]["own_record"]
    print(f"\nAttacks on {a['people']} real people's records (the attacker holds the person's conversations and a "
          f"stranger's,\nand guesses which of the two the device holds)")
    print(f"  every update the person sent       {100 * a['share_right']:.0f}% right "
          f"({100 * a['interval'][0]:.0f}%-{100 * a['interval'][1]:.0f}%), epsilon shown at least {a['epsilon_shown']:.2f}")
    print(f"  without noise: every update        {100 * b['share_right']:.0f}% right")
    m = a["mu_between_the_two_records"]
    print(f"  the two records' updates are mu {m['median']:.2f} apart (median; {m['p05']:.2f}-{m['p95']:.2f} for 9 people "
          f"in 10), of the {a['receipts']['mu']:.2f} the receipts allow")
    from twin_privacy_receipts.audit import wilson
    within = wilson(a["right"], a["people"], z=3.09)[0] <= a["receipts"]["share_right_at_most"]
    print(f"  {'ok  ' if within else 'FAIL'} the attack stays within the receipts (at most "
          f"{100 * a['receipts']['share_right_at_most']:.0f}%, tested at 99.9%)")
    ok = ok and within

    removed = removal.report(run_dir, evaluate=lambda flat: {"loss": twin.score(flat, scoring)["loss"]})
    ok = ok and removed is not None and removed["ok"]

    summary.update({"with_noise": results[True], "without_noise": results[False], "removal": removed,
                    "verification": json.loads((run_dir / "verification.json").read_text())["checks"],
                    "checks_passed": bool(ok), "seconds": time.time() - t0})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nSummary: {run_dir}/summary.json\nFinished in {time.time() - t0:.0f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
