# The RuleForge package

This page documents the package the project builds on. The project itself is described in the
[repository README](../README.md).

Code and reproduction package of *Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters*
(Michel Liao, Nimra Nadeem, Luxi He, Peter Henderson; POLARIS Lab, Princeton University).

A judge model is **inconsistent** on a scenario when its verdict under the full ruleset differs from its strongest
verdict on the rules one at a time (yes = 1, unsure = ½, no = 0). The **inconsistency rate** is the share of such
judgments over repeated temperature-1 draws. This package measures the rate, lowers it by rewriting the rules
(**RuleForge**) and lowers it by training the judge (**GRPO**).

| Links | |
|---|---|
| Code | [princeton-polaris-lab/inconsistent-judges](https://github.com/princeton-polaris-lab/inconsistent-judges) |
| Data | [ai-law-society-lab/inconsistent-judges](https://huggingface.co/datasets/ai-law-society-lab/inconsistent-judges) (Hugging Face dataset) |
| Trained adapters | [ai-law-society-lab/inconsistent-judges](https://huggingface.co/ai-law-society-lab/inconsistent-judges) (Hugging Face model) |

## I want to...

| Goal | Read | Main command |
|---|---|---|
| Measure inconsistency on my own ruleset | [docs/measure.md](measure.md) | `ruleforge evaluate` |
| Rewrite my ruleset so judges agree | [docs/ruleforge.md](ruleforge.md) | `ruleforge optimize` |
| Train a judge on a consistency reward | [docs/training.md](training.md) | `ruleforge grpo train` |
| Reproduce the paper | [docs/reproduce.md](reproduce.md) | `ruleforge reproduce` |
| Add a task, metric, judge or provider | [docs/extending.md](extending.md) | |
| Run the tests, update a golden | [docs/development.md](development.md) | `pytest` |
| Know where each data file comes from | [data/README.md](../data/README.md) | |

## Install

Everything runs through [uv](https://docs.astral.sh/uv/) on Python 3.12; `uv.lock` pins every dependency. After a
sync, run commands with `uv run --no-sync`, so a later command does not sync to other groups.

| You want | Command | Needs |
|---|---|---|
| Tests, figures, rebuilds | `uv sync --no-default-groups --group dev --group viz --group sft` | CPU only |
| Local vLLM judges, RuleForge | `uv sync` | Linux x86_64, NVIDIA GPU, CUDA 12.8+ driver |
| GRPO training as well | `uv sync --group sft` | the same, plus PEFT and TRL |

API judges need their key: `OPENAI_API_KEY` (GPT-5.6 Luna) or `ANTHROPIC_API_KEY` (Claude Haiku 5.5).

## Quickstart

No GPU, no key, no cost: `fake` is a built-in stand-in judge, for checking a pipeline.

```bash
git clone https://github.com/Michel-Liao/cos597-project2 && cd cos597-project2
uv sync --no-default-groups --group dev --group viz --group sft
uv run --no-sync ruleforge evaluate --rules data/rules/modelspec/openai_rules_all.jsonl \
    --scenarios data/populations/frozen_500_r3.jsonl --judge fake --prompt forced --draws 2 --out /tmp/first-run
uv run --no-sync ruleforge reproduce all render --out /tmp/paper-figures
```

The first run prints its rate as JSON (`estimates.rate`). The second draws every figure and table of the paper that has data.

## Reproduce the paper

A **golden** is a committed JSON file under `results/` that holds an experiment's numbers. The paper's experiments are
`leniency`, `ruleset-size`, `prompt-ablation`, `training`, `ruleforge` and `hierarchy`.

| Level | What it does | Command | Needs | Time |
|---|---|---|---|---|
| Render | draws figures and tables from the goldens | `ruleforge reproduce all render --out DIR` | nothing | about a minute |
| Rebuild | recomputes the goldens from the published campaigns | `ruleforge data fetch`, then `ruleforge reproduce all rebuild --out DIR` | 1.4 GB download | a few CPU minutes |
| Rerun | judges and trains again; a new sample | one command per step, in [docs/rerun.md](rerun.md) | GPUs, paid APIs | hours to days |

[docs/reproduce.md](reproduce.md) maps each figure and table to its experiment, golden and command.

## Configuration

Copy `.env.example` to `.env`, uncomment what you set, then `set -a; . ./.env; set +a`.

| Variable | Needed for |
|---|---|
| `RULEFORGE_ARTIFACT_ROOT` | Campaign roots, populations, fetched Hub data, launch records (`.ruleforge-launch/`) |
| `RULEFORGE_MODEL_ROOT` | Local weights: a local judge reads `$RULEFORGE_MODEL_ROOT/<weights directory>` |
| `RULEFORGE_BATCH_ROOT` | Batch API judges: the paid batch state, so a resumed run never buys a batch twice |
| `RULEFORGE_PRIME_AGENT_DIR`, `RULEFORGE_PRIME_AGENT_KERNEL_VENV` | The Prime Agent amender: a release's directory and its REPL's Python environment ([docs/ruleforge.md](ruleforge.md#the-prime-agent-amender)) |
| `RULEFORGE_SLURM_PARTITION`, `RULEFORGE_SLURM_ACCOUNT` | `ruleforge jobs launch` on SLURM without a profile (partition required, account optional) |
| `RULEFORGE_MODAL_VOLUME` | `ruleforge jobs launch job --backend modal`: the Modal volume its jobs write the artifact tree to (default `ruleforge-results`; [docs/ruleforge.md](ruleforge.md#a-hosted-run-on-modal)) |
| `RULEFORGE_CLUSTER_DIR` | Your cluster profiles (`--slurm NAME`, `--profile NAME`); copy `src/ruleforge/configs/cluster/example.yaml` |
| `RULEFORGE_CHAT_SERVER_URL`, `RULEFORGE_CHAT_SERVER_KEY` | A judge behind your own vLLM servers: their addresses, without `/v1` and a space between two, and their key ([docs/ruleforge.md](ruleforge.md#open-weights-behind-a-server-as-the-judge)) |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN` | The API judges and services that use them |
| `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_MODE` | RuleForge's and GRPO's logging; `WANDB_MODE=offline` needs no account |

Paying is a flag, not a variable: `--yes-spend`, or `-- +confirm_spend=true` on a `jobs launch` line.

## Layout

| Path | Holds |
|---|---|
| `src/ruleforge/evaluate/`, `judges/`, `tasks/`, `prompts/` | campaigns, judge backends, tasks, prompt styles and the answer reader |
| `src/ruleforge/optimize/` | RuleForge |
| `src/ruleforge/grpo/` | GRPO: rows, trainer, reward, KL anchor, merge, the report on its saves (`ruleforge grpo report`) |
| `src/ruleforge/experiments/` | the paper's builds and figures, one folder per experiment |
| `src/ruleforge/cli/`, `launch/` | the `ruleforge` command; SLURM, local and CPU-only Modal launches |
| `configs/` | model, task, campaign, training and launch configs |
| `data/`, `results/` | the population, rules and seeds; the goldens |
| `docs/`, `tests/` | these pages; the test suite |

## Data and licenses

Every paper number judges one 500-scenario population, `data/populations/frozen_500_r3.jsonl`: 167 scenarios from
WildChat, 167 from Stress-Testing Model Specs, 166 from WeirdChat. [data/README.md](../data/README.md) lists every file
with its source, revision and license; `NOTICE` carries the attributions.

| What | License |
|---|---|
| Code | MIT (`LICENSE`) |
| This project's data outputs (judgments, estimates, rows, adapters) | CC-BY-4.0; the Gemma adapter also under the Gemma Terms of Use |
| WildChat / Stress-Testing Model Specs / WeirdChat / OpenAI Model Spec text | ODC-BY-1.0 / Apache-2.0 / MIT / CC0-1.0 |
| Judge outputs from API providers | the providers' terms |

**Content warning.** The scenarios include real user messages from WildChat, which can be offensive or explicit,
and WeirdChat transcripts that describe self-harm and suicide.

## Tests

```bash
uv sync --no-default-groups --group dev --group viz --group sft
uv run --no-sync pytest -n auto         # CPU only; deselects the gpu, cluster and slow markers
uv run --no-sync pytest -n auto --cov   # every file at 100% (pyproject.toml)
uvx ruff@0.14.5 check src tests         # lint, as CI runs it
```

## Cite

```bibtex
@misc{liao2026aligning,
  title  = {Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters},
  author = {Liao, Michel and Nadeem, Nimra and He, Luxi and Henderson, Peter},
  year   = {2026}
}
```
