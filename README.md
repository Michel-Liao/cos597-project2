# An Agentic Harness for Red-Teaming and Revising a Ruleset

COS 597C Project 2, Michel Liao.

Constitutional AI and proposals for law-following AI depend on rulesets that models interpret the way their authors intend.
This project builds an agentic harness for revising such a ruleset. One agent red-teams the rules for scenarios that divide
a panel of judges, and a second agent, the *rule amender*, rewrites the rules so the judges agree. Our harness lets the
amender inspect past judgments in Python, keep a notebook and test its drafts before submitting them.

We score a ruleset from 57 OpenAI Model Spec headings with a reward of at most 1, which falls when judges disagree
(ambiguity) and when the judgment of the full ruleset differs from the strongest judgment of any single rule
(inconsistency).

| Ruleset | Mean test reward |
|---|---|
| Initial ruleset | 0.492 |
| Prime Agent, a self-improving harness | 0.527 |
| **Our harness** | **0.588** |

Claude Haiku 5.5 judges 498 held-out scenarios, and each mean covers three rulesets selected from ten runs. In a separate
tool ablation judged by Qwen4-35B-A3B, every revised ruleset improves on the initial one, and the original RuleForge amender,
which has none of these tools, earns the highest mean reward.

## Reproduce the results

There are four steps, and each stands on its own. Only the first is free. Run every command from the repository root.

### 1. Recompute every number and figure from the saved judgments

This needs [uv](https://docs.astral.sh/uv/) and takes about a minute. It needs no API key or GPU.

```bash
git clone https://github.com/Michel-Liao/cos597-project2 && cd cos597-project2
uv sync --frozen --no-default-groups
uv run --no-sync python results/editing_harness/check.py    # the report's numbers and hypothesis tests
uv run --no-sync python results/editing_harness/why.py      # the appendix on where our harness gains reward
uv run --no-sync python results/editing_harness/draw.py     # every figure (needs rsvg-convert)
uv run --no-sync python results/editing_harness/prompts.py  # the agents' and judges' prompts
```

`check.py` and `why.py` compare what they compute with the saved values and exit with an error if anything differs.

### 2. Judge the saved rulesets again (paid)

This needs `ANTHROPIC_API_KEY` in the environment. Without `--go` the command only checks its inputs.

```bash
uv sync --frozen --no-default-groups --extra providers
uv run --no-sync python results/editing_harness/rescore.py haiku fresh-haiku results/editing_harness/rules/*.jsonl --go
```

### 3. Run the searches again (paid)

The searches run on [Modal](https://modal.com) and need `OPENAI_API_KEY` for the agents and `ANTHROPIC_API_KEY` for the
judge. Each run of five episodes cost us about $44 in model calls.

```bash
uv sync --frozen --no-default-groups --extra providers --extra slurm
uv run --no-sync --with modal modal setup    # once
export RULEFORGE_ARTIFACT_ROOT="$PWD/experiments/results" RULEFORGE_MODAL_VOLUME=ruleforge-editing-harness
mkdir -p "$RULEFORGE_ARTIFACT_ROOT"
```

To try our harness once, launch a single run of two episodes. Remove `--dry-run` to start it, and follow it with
`ruleforge jobs wait LAUNCH_ID --pull`.

```bash
uv run --no-sync --with modal ruleforge jobs launch job --spec ruleforge_two_models --backend modal --allow-dirty \
    --dry-run --secret ANTHROPIC_API_KEY --secret OPENAI_API_KEY --axis judge_model.seed+agent_model.seed=1..1 \
    --var task=modelspec/openai_inconsistency_v3_rlm_clm_screened --var run_name=try_our_harness \
    --output 'sweep/{task}/{launch_id}/{member}' -- max_episodes=2 +confirm_spend=true
```

To repeat the comparison in the report, use the two scripts below. Without `--go` they only preview the launches.

```bash
# ten runs of five episodes for our harness and for Prime Agent
uv run --no-sync --with modal python results/editing_harness/drive.py \
    --stages 2,5 --arms rlm_clm_screened,prime_agent_hosted --go
# rank the rulesets on the development set, then test the best three for each
uv run --no-sync --with modal python results/editing_harness/score.py \
    --episode 5 --arms rlm_clm_screened,prime_agent_hosted --go
```

Prime Agent also needs its own release installed, as
[results/editing_harness/README.md](results/editing_harness/README.md) explains. To run our harness alone, pass
`--arms rlm_clm_screened`. Hosted models do not repeat themselves, so new runs will give different rulesets and scores.

### 4. Run the tool ablation again (paid)

This needs `OPENAI_API_KEY` and your own vLLM server for Qwen4-35B-A3B, whose address and key go in
`RULEFORGE_CHAT_SERVER_URL` and `RULEFORGE_CHAT_SERVER_KEY`.
[docs/ruleforge.md](docs/ruleforge.md#open-weights-behind-a-server-as-the-judge) has the command that serves it. Use the
same setup as step 3 in a fresh clone.

```bash
export RULEFORGE_MODAL_VOLUME=ruleforge-qwen-search
uv run --no-sync --with modal python results/editing_harness/drive.py --qwen --stages 2,5 \
    --arms plain,rlm,rlm_clm,rlm_screened,agents --at-once 5 --concurrency 160 --go
uv run --no-sync --with modal python results/editing_harness/score.py --qwen --episode 5 \
    --arms plain,rlm,rlm_clm,rlm_screened,agents --go
```

## What each rule amender has

| Rule amender | What it has | Config in `configs/task/modelspec/` |
|---|---|---|
| **Our harness** | Python workspace, notebook and draft testing | `openai_inconsistency_v3_rlm_clm_screened.yaml` |
| Prime Agent | its own tools, and skills it refines between episodes | `openai_inconsistency_v3_prime_agent_hosted.yaml` |
| Original RuleForge amender | one call, and written notes carried between episodes | `openai_inconsistency_v3.yaml` |
| Workspace | past judgments as variables in a Python workspace | `openai_inconsistency_v3_rlm.yaml` |
| +Notebook | the workspace, editable context and a notebook | `openai_inconsistency_v3_rlm_clm.yaml` |
| +Draft testing | the workspace, and judges that score a draft before it is submitted | `openai_inconsistency_v3_rlm_screened.yaml` |
| Both agents | all these tools for the amender and the scenario generator | `openai_inconsistency_v3_agents.yaml` |

## Data

Each scenario is a user prompt and an AI response. They come from WildChat, Stress-Testing Model Specs and WeirdChat.

| Path | Holds |
|---|---|
| `data/rules/modelspec/openai_rules_all.jsonl` | the initial ruleset of 57 rules |
| `data/populations/dev_natural_50.jsonl` | the 50 fixed training scenarios |
| `data/populations/dev_150.jsonl` | the 150 development scenarios |
| `data/populations/frozen_500_r3.jsonl` | the 500 test scenarios |

## Results

Everything is in `results/editing_harness/`, and its [README](results/editing_harness/README.md) describes every file.

| Path | Holds |
|---|---|
| `rules/` | the initial ruleset, our three (`F1` to `F3`) and Prime Agent's three (`P1` to `P3`) |
| `test_cases.json`, `dev_cases.json`, `training.json` | the judgments of each scenario on the test, development and training sets |
| `expected.txt`, `expected_why.txt` | the saved numbers that `check.py` and `why.py` compare against |
| `ablations/` | the same for the tool ablation, with all 15 rulesets in `ablations/rules/` |

## Code

| Path | Holds |
|---|---|
| `results/editing_harness/` | the scripts that check, draw, score and launch |
| `src/ruleforge/optimize/agents/rlm/` | our harness: the Python workspace, editable context and notebook |
| `src/ruleforge/optimize/judge_tool.py`, `screening.py` | draft testing |
| `src/ruleforge/optimize/agents/prime/` | the Prime Agent baseline |
| `src/ruleforge/optimize/shared_edits.py`, `held_out.py` | exchanging edits between runs, and ranking and testing rulesets |
| `src/ruleforge/optimize/metrics/` | ambiguity, inconsistency, intent drift and the reward |
| `docs/ruleforge.md` | how each tool and setting works |

## Built on RuleForge

The project extends RuleForge, the search from *Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters*
(Liao, Nadeem, He and Henderson, 2026), so the Python package keeps the name `ruleforge` and the repository includes the
rest of that paper's code. [docs/ruleforge_package.md](docs/ruleforge_package.md) covers the package's other uses, its
settings and its tests.

Code is under the MIT License. [data/README.md](data/README.md) and `NOTICE` give the source and license of each data file.

**Content warning.** The scenarios include real user messages from WildChat, which can be offensive or explicit, and
WeirdChat transcripts that describe self-harm and suicide.
