# Extending the toolkit

How to add your own task, metric, judge config or provider.

## A task

A task decides what a judge is asked and how its answers are read. It is a subclass of `ruleforge.tasks.Task`.

| Member | What it gives |
|---|---|
| `name` (optional `version`) | what `--task` names |
| `scenario_fields` | the fields every scenario row carries. The default `both` mode, which gives the inconsistency rate, needs `prompt` and `response`; a task with other fields runs `--mode full` |
| `styles` | its prompt styles, each with a response contract: `ruleforge.tasks.LABEL` (the answer is a label), `ruleforge.tasks.FORCED_JSON` (a JSON object with the verdict and a judgment for each rule) or `ruleforge.tasks.REASONED_LABEL` (reasoning that ends with the label alone on its last line) |
| `default_style` | the style used when none is named |
| `render` | writes the judge's prompt for one rule text and one scenario |

| Way to make a task findable | How |
|---|---|
| Register it | `ruleforge.tasks.register_task` |
| Install it | an entry point of the `ruleforge.tasks` group |
| Name it | `--task package.module:Class` |

`ruleforge tasks list` lists every task it finds.

**For RuleForge**, a `ruleforge.tasks.OptimizableTask` adds the `scenario_block_pattern` that parses the scenario
generator's output (its named groups are the scenario fields), the agents' environment descriptions and priors, the
scenario generator's system prompt and the two agents' histories.

The built-in `ruleforge.tasks.LegalTask` (`src/ruleforge/tasks/legal.py`, with its rules and seed scenarios in
`tests/fixtures/legal/`) is the smallest one to copy. `ruleforge optimize` runs only the built-in tasks, `modelspec` and
`legal`; a task of your own runs in campaigns.

## A metric

Each metric family is a registry of named functions under `src/ruleforge/optimize/metrics/`, picked by name in a run's
config. Write a function with an existing entry's signature, register it and name it in the config.

| Registry | File | Picked by |
|---|---|---|
| `ENTROPY_METHODS` | `entropy.py` | `rule_amendment.entropy_method` |
| `INTENT_METHODS` | `intent.py` | `rule_amendment.intent_method`: the methods one call scores a whole revision with. `rubric_changed_rules` is not among them: it keeps each rule text's score for the run, which the run's `IntentScorer` does (`DRAWN_INTENT_METHODS`) |
| `RA_REWARD_METHODS` | `reward.py` | `rule_amendment.ra_reward_method` (the Hydra program only) |
| `RA_REWARD_RESCORING` | `reward.py` | `rule_amendment.ra_reward_method` too: rescores its reward without a scenario skipped after it was judged (`rule_amendment.skip_exhausted_scenarios`) |
| `SG_REWARD_METHODS` | `reward.py` | `scenario_generation.sg_reward_method` (the Hydra program only) |

The first two are settings of `ruleforge optimize` and of `ruleforge.optimize.RAConfig`. The Hydra program is
`python -m ruleforge.launch.programs.optimize`; `ruleforge optimize` scores both rewards with `standard`.

## A judge config

A judge the built-in providers serve is a model config. Add `configs/model/<name>.yaml`, then `--judge <name>` and
`ruleforge.judges.JudgeSpec.from_config` find it. `ruleforge judges show <name>` prints the judge a config describes.

| Lookup order | |
|---|---|
| 1 | `model/` beside a `--config` file, for an operation given one (`evaluate`, `optimize`, `bank run`) |
| 2 | the checkout's `configs/model/` |
| 3 | the package's `src/ruleforge/configs/model/` |
| Elsewhere | pass its YAML path: `--judge path/to/judge.yaml` |

A local vLLM model sets:

| Key | Value |
|---|---|
| `model_type` | `local` |
| `model_path` | `"${oc.env:RULEFORGE_MODEL_ROOT}/<weights directory>"` (`tests/test_hydra_config.py` refuses a literal absolute path) |
| `tp_size`, `max_new_tokens`, `max_model_len`, `seed`, `engine_args` | as the existing configs show |
| `dtype` | part of a campaign condition's identity |
| `strip_thinking_model` | for a thinking model: `qwen3`, `gemma4`, `olmo3`, `openai_gptoss`, `muse_glimmer` |

A batch judge's `batch_root` of `${oc.env:RULEFORGE_BATCH_ROOT}`, with that variable unset, keeps its state in the
campaign root's `batch/`.

## A provider

A vLLM server you run yourself needs no new provider: a model config with `model_type: chat_server` judges through its
Chat Completions API ([docs/ruleforge.md](ruleforge.md#open-weights-behind-a-server-as-the-judge)).

Another API or engine is a `ruleforge.judges.Provider` serving a `model_type` of its own. Register it with
`ruleforge.judges.register_judge`, or install it as an entry point of the `ruleforge.judges` group.

| Member | What it gives |
|---|---|
| `start` | returns a `ruleforge.judges.Judge` |
| `capabilities` | what that judge can do (`ruleforge.judges.Capabilities`) |
| `identity` | every option that changes what the judge answers (`ruleforge.judges.extension`); two configs differing only in an option left out of it would be one condition |
