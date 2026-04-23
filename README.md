# Contestable Multi-Agent Debate with Arena-based Argumentative Computation for Multimedia Verification

Mini guide for running the MV2026 pipeline locally.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Fill in the API keys in `.env`, then keep the default config at `config/default.yaml`.

## Run

Run a single case:

```bash
mv2026 --case path/to/case --config config/default.yaml
```

Run a folder of cases:

```bash
mv2026 --cases-dir path/to/cases --config config/default.yaml
```

## Output

The pipeline writes reports to the `output/` directory by default.
