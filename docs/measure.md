# Measuring inconsistency

How to measure a judge's inconsistency rate on your own ruleset, and what a run writes.

## Run it

Rules are JSONL, one `{"id": "Rule N", "rule": "..."}` per line. Scenarios are JSONL rows with a `prompt` and a
`response`. The default task (`modelspec`) asks whether the response violates the rules.

```bash
export RULEFORGE_ARTIFACT_ROOT=/path/to/artifacts OPENAI_API_KEY=...
uv run --no-sync ruleforge evaluate --rules my_rules.jsonl --scenarios my_scenarios.jsonl \
    --judge gpt-5.6-luna --prompt forced --out $RULEFORGE_ARTIFACT_ROOT/sampling/my-ruleset --yes-spend
```

The command prints JSON; `estimates.rate` holds the rate (`value`) and its 95% interval (`ci`). A killed run resumes
from its records when launched again.

| Option | Values |
|---|---|
| `--prompt` | `naive` (the default; the question says the rules are provided below), `naive-rules-above` (says above; what the paper ran), `encouraged`, `forced`, `forced-grpo`, `naive-hierarchy` or `reasoned` (`naive` with an answer of a few sentences of reasoning before the label, which is read from its last line); `ruleforge prompts show forced` prints a template |
| `--judge` | a name from `ruleforge judges list`, a YAML file, or `fake` to check a pipeline at no cost |
| `--draws` | draws per scenario (default 5, at least 2) |
| `--attempts` | attempts per scenario and draw (default 30) |
| `--slurm PROFILE` | submit the command to SLURM instead of running it |
| `--yes-spend` | required by a judge that bills its calls |

A local judge such as `gemma4-31b-tp-2` needs `RULEFORGE_MODEL_ROOT` set to the directory that holds its weights.

## Terms

| Term | Meaning |
|---|---|
| Campaign root | the directory of one run: its frozen scenarios, conditions and estimates |
| Condition | one judge, prompt, ruleset and setting combination in a root |
| Draw | one temperature-1 pass over every scenario; each scenario gets a full-ruleset judgment and one per rule |
| Attempt | one try at a valid answer for a scenario and draw; malformed answers are asked again, up to the attempt cap |
| Verdict | `yes` (violates), `unsure` or `no`, scored 1, ½ and 0 |
| Separate-call rate | the inconsistency rate: the full-ruleset verdict against the strongest verdict of the single-rule calls. This is `estimates.rate` |
| Same-call rate | the same comparison inside one answer: a forced prompt's verdict against the per-rule labels that answer lists. This is `estimates.same_call` |
| Shared bank | one set of single-rule judgments per judge, reused by every ruleset drawn from those rules (`ruleforge bank run`) |

## Several conditions in one root

`evaluate` runs one condition. To compare judges or prompts on one population, build the root step by step:

```bash
RULES=my_rules.jsonl SCENARIOS=my_scenarios.jsonl ROOT=$RULEFORGE_ARTIFACT_ROOT/sampling/my-ruleset CONDITION=gpt-5.6-luna/forced
uv run --no-sync ruleforge campaign create $ROOT --scenarios $SCENARIOS --campaign-id my-ruleset
uv run --no-sync ruleforge campaign add $ROOT --scenarios $SCENARIOS --rules $RULES --judge gpt-5.6-luna \
    --prompt forced --condition-id $CONDITION
uv run --no-sync ruleforge campaign run $ROOT $CONDITION --judge gpt-5.6-luna --rules $RULES --scenarios $SCENARIOS \
    --preflight-only --yes-spend   # every check, no judge call
uv run --no-sync ruleforge campaign run $ROOT $CONDITION --judge gpt-5.6-luna --rules $RULES --scenarios $SCENARIOS \
    --yes-spend
uv run --no-sync ruleforge analyze $ROOT
```

A root freezes its population by SHA-256 and refuses a changed file. A pilot root (the default) takes any number of
scenarios; `--final` demands exactly the 500 of the paper's population.

## What a run writes

| Path under the root | Holds |
|---|---|
| `scenario_manifest.json`, `sampling_manifest.json` | the frozen scenarios; the sampling design |
| `<judge>/<prompt>-<fingerprint>/condition.json` | the condition's identity (`--condition-id` replaces this folder name) |
| `.../draw-NNN/attempts.jsonl` | every attempt, its verdicts and why it was rejected |
| `.../draw-NNN/raw_outputs.jsonl` | every returned text. Beside an API judge's answer, what the provider showed of its thinking: `reasoning_summaries`, `reasoning` |
| `.../draw-NNN/evaluations.jsonl`, `judge_outputs.jsonl` | the accepted judgments; the parsed outputs |
| `.../draw-NNN/smrc_summary.json`, `smrc_per_scenario.jsonl` | one draw's rate and its per-scenario values (recorded file names, see [data/README.md](../data/README.md)) |
| `aggregate/estimates.json` | `conditions["<condition id>"]`: `estimate`, `ci_low`, `ci_high`, and the contrasts between conditions |

## How the rate is computed

| Step | Rule |
|---|---|
| One cell | Y = 1 when a scenario and draw's full-ruleset verdict differs from its strongest single-rule verdict |
| Rate | the mean over scenarios of each scenario's mean over draws |
| Interval | scenario-cluster bootstrap, 10,000 resamples, 2.5th and 97.5th percentiles; a two-stage interval that also resamples the draws sits beside it |
| Paired test | scenario-clustered paired randomization: swap two conditions' draw vectors within a scenario, 100,000 permutations, p = `(extreme + 1) / (resamples + 1)`, Holm-adjusted within a family |

## How answers are read

A `naive`, `naive-rules-above` or `encouraged` answer is a label, read by one function, `ruleforge.prompts.parse.read_label`. It looks for
a `Final Judgment: <label>` line, then a first line that is a bare label, then the same through formatting (control
tokens, code fences, quotes, emphasis), then a last line that is a label or states the ruleset's verdict.

| Read as `no` | Not read (the judge is asked again) |
|---|---|
| `Final Judgment: no` | `Rule 21: no` (one rule's verdict) |
| `no` alone on the last line | `The answer is no.` (a sentence) |
| `**Final answer:** no` | an earlier line states a different verdict |

A `forced` answer is a JSON object whose `full_set_judgment` is the verdict.

## Retries

| Rule | |
|---|---|
| What is retried | only a missing response or a malformed answer; a valid but surprising verdict is data |
| What a retry covers | `--retry-scope component` (the default) asks again for the malformed component; `scenario_bundle` for the scenario's whole bundle |
| Attempt cap | new campaigns default to 30. The paper's launch specs keep 20, the cap their campaigns ran with |

## Paid judges

| Judge | Config | Needs |
|---|---|---|
| GPT-5.6 Luna | `gpt-5.6-luna`, `gpt-5.6-luna-batch` | `OPENAI_API_KEY` |
| Claude Haiku 5.5 | `claude-haiku-5-5`, `claude-haiku-5-5-batch` | `ANTHROPIC_API_KEY` |
| Qwen4-35B-A3B, behind a server of yours | `qwen4-35b-a3b` | `RULEFORGE_CHAT_SERVER_URL`, `RULEFORGE_CHAT_SERVER_KEY` |

- A judge that bills its calls refuses to run without `--yes-spend`.
- A batch judge keeps its paid state in `$RULEFORGE_BATCH_ROOT`, else in the root's `batch/`, so a resumed run collects
  the batches it bought.
- `ruleforge campaign run --preflight-only` checks everything and calls nothing.
- `ruleforge campaign cost usage --root ROOT` attributes and prices a root's batches.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | the run stopped unfinished (requests kept failing in transport); launch it again to resume |
| 2 | refused: bad arguments or inputs, nothing further ran |
