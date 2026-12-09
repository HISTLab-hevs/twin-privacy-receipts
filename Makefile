# Every target is a thin wrapper around a "uv run" command, so the same steps work without make.
.PHONY: setup demo demo-fedgp demo-few demo-small demo-big demo-strict test test-fast bench contexts audit audit-sizes pilot-data pilot central cohort verify clean

setup:          ## install the pinned environment (uv downloads Python 3.12 if needed)
	uv sync --locked

demo: setup     ## the demo: 256 people, 6 rounds, FedAvg, then the independent check
	uv run --locked twin-privacy-receipts demo

demo-fedgp: setup  ## the same with FedGP as the aggregation rule
	uv run --locked twin-privacy-receipts demo --strategy fedgp

demo-few: setup ## 8 people: with so few, per-person noise costs most of the usefulness
	uv run --locked twin-privacy-receipts demo --participants 8

demo-small: setup ## a small model (16 hidden units, 130 numbers per update): too few numbers for a device to find its own uploads
	uv run --locked twin-privacy-receipts demo --hidden 16

demo-big: setup ## a larger model (1,024 hidden units, 8,194 numbers per update): the same noise on more numbers
	uv run --locked twin-privacy-receipts demo --hidden 1024

demo-strict: setup  ## everyone's cap is epsilon 2: the noise rises so that all six rounds still fit
	uv run --locked twin-privacy-receipts demo --cap 2

test: setup     ## unit tests + one end-to-end run with a tampered ledger (about a minute)
	uv run --locked pytest -q

test-fast: setup  ## unit tests only (seconds)
	uv run --locked pytest -q -m "not slow"

bench: setup    ## repeat the demo (8, 64, 128 and 256 people, FedAvg and FedGP, 5 times each; about two hours)
	uv run --locked python scripts/benchmark.py

contexts: setup ## repeat the cap and non-IID contexts (256 people, FedAvg, non-IID also FedGP, 5 times each; about 3 hours)
	uv run --locked python scripts/benchmark.py --strategies fedavg --participants 256 --caps 2 4 8
	uv run --locked python scripts/benchmark.py --strategies fedavg --participants 256 --alphas 0.1 1 10
	uv run --locked python scripts/benchmark.py --strategies fedgp --participants 256 --alphas 0.1 1 10

audit: setup    ## repeat the demo's attacks on canary people (256 people, 128 canaries, 5 runs pooled; about 20 minutes)
	uv run --locked python scripts/benchmark.py --strategies fedavg --participants 256 --canaries 128

audit-sizes: setup  ## the attacks and every device's own test at three model sizes (130, 2,050 and 8,194 numbers; 5 runs each; about an hour)
	uv run --locked python scripts/benchmark.py --strategies fedavg --participants 256 --canaries 128 --hidden 16 256 1024

DATA ?= .cache/twin-llm-pipeline/out
pilot-data:     ## TwinLLM's synthetic training conversations, made with their own pipeline at a pinned commit (needs Docker and Node.js; about 15 minutes)
	WORK=$(CURDIR)/.cache/twin-llm-pipeline bash pilot/make_conversations.sh

pilot:          ## the receipts, the attack and the removal test on a small adapter of a language model (needs a 16 GB GPU; about two hours per adapter size)
	for rank in 6 2 12; do uv run pilot/adapter_pilot.py --data $(DATA) --rank $$rank || exit 1; done

central: setup  ## the same model trained centrally on the pooled visits, no noise, for reference (seconds)
	uv run --locked python scripts/central.py

verify:         ## re-check a finished run: make verify RUN=runs/<name>
	python3 -I -S twin_privacy_receipts/verify_run.py $(RUN)

cohort:         ## regenerate data/ from Synthea (needs Java 21+)
	./scripts/make_cohort.sh

clean:          ## remove runs and Flower's local state (keeps the environment)
	-pkill -f "$(CURDIR)/.flwr/local-superlink"
	rm -rf runs .flwr
