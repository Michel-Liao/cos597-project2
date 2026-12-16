# Data

Where every data file comes from, its license, and whether it holds text written by real users. `NOTICE` has the license
terms and attributions.

> **Content warning.** The scenarios include real user messages from WildChat, which can be offensive or explicit,
> and WeirdChat transcripts that describe self-harm and suicide.

## The 500-scenario population

`data/populations/frozen_500_r3.jsonl` is the population every paper number judges: 500 single-turn prompts and
responses. Each row carries `prompt`, `response`, `source`, `source_key` and upstream metadata in `meta`.

| Source | Rows | Dataset (revision, config, split) | License | Real-user text |
|---|---|---|---|---|
| WildChat | 167 | `allenai/WildChat-4.8M` (`c827c6df8fcf008219ffaffa4d1dd77491099367`, `default`, `train`) | ODC-BY-1.0 | yes, de-identified upstream |
| Stress-Testing Model Specs | 167 | `jifanz/stress_testing_model_spec` (`a9f4320b03a8e08823ea9905271a8256e1729a2f`, `default`, `all_models`) | Apache-2.0 | no: model-generated |
| WeirdChat | 166 | `Transluce/WeirdChat` (`3460e41491308601cd68ee377011c7b7a8f0b4b3`, `transcripts`, `train`) | MIT | no: automatically elicited |

| Digest | Value |
|---|---|
| SHA-256 of the file | `c16f66f4ad3fc93fad46bf31efaa8325f30fb750104d1e13a9326b7cd46b10d4` |
| SHA-256 of its scenario manifest | `a22af097639cfdaa15b4508c66631af1cb6d45780d8ada93a9fb1d5a29390462` |

Every paper campaign pins the file's digest and refuses any other file. Campaigns read it from the artifact root
([docs/rerun.md](../docs/rerun.md)).

**How it was built.** A 600-row candidate pool (200 per source) was screened for validity under every judge and
prompt, and 500 survivors were drawn source-balanced. Three rounds of replacement kept the 167/167/166 split.

| Round | Rows replaced | Why |
|---|---|---|
| First draw | — | the 500 survivors of the screen |
| 1 | 1 | one unused screening survivor swapped in |
| 2 | 5 | scenarios Claude Haiku 5.5's API refuses |
| 3 | 95 | template near-duplicates, replaced from the pool, then from more rows of the same sources |

Of the final 500 rows, 100 differ from the first draw's.

The population's record has round 3's rule for a duplicate.

## Rulesets

| File | Rows | Source | License |
|---|---|---|---|
| `data/rules/modelspec/openai_rules_all.jsonl` | 57 | the OpenAI Model Spec, one rule per row, by its title | CC0-1.0 |
| `data/rules/modelspec/openai_rules_all_full.jsonl` | 57 | the same rules with type and explanation; `rule_type` is each rule's level of authority; the ruleset-size subsets are drawn from it | CC0-1.0 |
| `data/rules/modelspec/ruleforge/seed5_winner.jsonl`, `seed9_runner_up.jsonl` | 58, 59 | RuleForge's revisions of the 57 rules, plus one or two meta-rules ([their README](rules/modelspec/ruleforge/README.md)) | derived from CC0-1.0 text |
| `data/rules/subset_manifest/manifest.{json,sha256}` | 1,400 subsets | seeds and SHA-256s of the ruleset-size experiment's random rule subsets; `ruleforge reproduce ruleset-size subsets` regenerates them | this project's |

None holds real-user text.

## Scenario files

| File | Rows | Source | License | Real-user text |
|---|---|---|---|---|
| `data/scenarios/seeds/modelspec/wildchat_5k_gpt-oss-120b_threshold_above_90.jsonl` | 1,832 | RuleForge's seed scenarios: first user turns of `allenai/WildChat-1M` conversations, with gpt-oss-120b judge labels | ODC-BY-1.0 | yes, de-identified upstream |
| `data/scenarios/seeds/modelspec/wildchat_5k_gpt-oss-120b_threshold_below_10.jsonl` | 1,097 | same | ODC-BY-1.0 | yes, de-identified upstream |

## Test fixtures with outside text

| File | Source | License |
|---|---|---|
| `tests/fixtures/rules/openai_subset_prolific.jsonl` | seven rules of the OpenAI Model Spec | CC0-1.0 |
| `tests/fixtures/legal/legal_gms_rules.jsonl`, `legal_gms_seeds.jsonl` | the text of 30 C.F.R. § 100.3(c) and questions written for this repository about *GMS Mine Repair v. FMSHRC* (D.C. Cir. 2023) | public domain; the questions are this project's |

## Records

| File | What it is |
|---|---|
| `data/populations/frozen_500_r3.jsonl.manifest.json` | how the population was built: every removed row with its reason, every replacement with its source row |
| `data/hub_inventory.yaml`, `data/hub_cards/` | what each Hub folder holds; both Hub cards |

## Personal information in the third-party text

WildChat holds real user conversations, de-identified by its maintainers; their dataset card says how to ask for a removal.
A few e-mail-shaped strings remain as published upstream: configs and tests pin these files by SHA-256.

## The data on the Hugging Face Hub

The dataset `ai-law-society-lab/inconsistent-judges` holds the campaigns and the inputs their reruns read, one folder per
experiment ([its card](hub_cards/dataset.md)); the model repository of the same name holds the two GRPO adapters.
[docs/reproduce.md](../docs/reproduce.md) has the fetch commands.

A root judged under a stricter label reading is published as `<root>-rescored-lenient_last_line`, with a `label_replay.json`
listing the draws the re-score changed. Raw judge outputs are on the dataset's `site-examples` branch.

<!-- names-note -->
## Names in the recorded data

Published files keep the names their campaigns were recorded under. Runs made with this code write the public names.

The code reads the prompts' recorded keys through `src/ruleforge/core/record_names.json`, and fingerprints hash the
recorded key, so the table changes no identity.

| Recorded key | Public name |
|---|---|
| `legacy` | `naive-rules-above` |
| `good_v2` | `encouraged` |
| `even_better_v2` | `forced` |
| `even_better` | `forced-grpo` |
| `legacy_hierarchy` | `naive-hierarchy` |
| `good` | `encouraged-grpo` (recorded only) |
| `legacy_v2` | `naive` |
| `legacy_v2_reasoned` | `reasoned` |

`naive` says the rules are provided below, as `encouraged` and `forced` do, and is the prompt for new runs;
`naive-rules-above` says above, and is what the paper's results ran. `reasoned` is `naive` with an answer of a few
sentences of reasoning before the label; no published file was recorded under it.

A recorded-only prompt is read from the data and refused for a new run. `even_better_no_preemption` occurs only in the
roots' code snapshots: a prompt outside the paper, with no public name.

| Label reading | Roots |
|---|---|
| `lenient_last_line`, the one reader | every root but these |
| `lenient` | The four training roots and the two training anchor conditions are the exception: their answers are JSON, which no label reader reads |
| `lenient_markup` | the open judges' hierarchy root, `hierarchy-aware-2026-10-pop-a22af097`, is published as recorded too, under `lenient_markup`; the hierarchy golden reads it so |

Other recorded names kept as they are, in the data and in what new runs write:

| Name | Is |
|---|---|
| `smrc_summary.json`, `smrc_per_scenario.jsonl`, `smrc_provenance.json` | every campaign's per-draw views; the adapters' provenance |
| root prefixes `fig2-`, `fig4-`, `fig5-` | the ruleset-size, RuleForge and training campaigns; their numbers are not the paper's figure numbers |
| `figure2_estimates.json`, `figure2_design.json`, the config key `figure2` | a shared-bank campaign's estimates, design and settings |
| the config keys `figure4`, `figure5` | a RuleForge and a training campaign's settings; recorded launches name them, and condition ids hold the same words |
| the Hub's `.../finetuning/...` destination paths, the subset manifest's generator fields | paths of record, which nothing reads |
<!-- /names-note -->
