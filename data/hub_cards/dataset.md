---
license: cc-by-4.0
tags: [ruleforge, multi-rule-consistency, llm-evaluation, not-for-all-audiences]
pretty_name: "Inconsistent judges: data behind the paper"
---

# Inconsistent judges: the paper's data

Data behind *Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters* (Michel Liao, Nimra Nadeem, Luxi He, Peter Henderson; POLARIS Lab, Princeton University). Code: https://github.com/princeton-polaris-lab/inconsistent-judges. Adapters: `ai-law-society-lab/inconsistent-judges` (model repository).

> **Content warning.** The scenarios include real user messages from WildChat and self-harm related content from WeirdChat. Tagged `not-for-all-audiences`.

## Layout

One folder per experiment, and all campaigns judge one 500-scenario population (`data/populations/frozen_500_r3.jsonl` in the code repository).

| file | holds |
|---|---|
| `roots/<root>.tar.zst`, `roots/<root>.files.sha256` | one campaign root's compact tier, members rooted at `sampling/<root>/`, and their digests |
| `SHA256SUMS` | every file's digest |
| `index.json` | each file's destination under an artifact root |

| folder | experiment | contents |
|---|---|---|
| `ruleset-size/` | inconsistency against ruleset size | five roots: per judge a bank condition plus ten seeded rule-subset ladders |
| `prompt-ablation/` | prompt ablation; leniency | seven roots of the `naive-rules-above`, `encouraged` and `forced` prompts for six judges |
| `ruleforge/` | RuleForge's revisions | the three-ruleset root and `inputs/` with the ten-seed sweep behind the revisions |
| `training/` | GRPO training | four roots (Gemma base and checkpoint-600; Qwen3-8B base and checkpoint-300); `selection/` (merge manifests, parity reports, selection records); `inputs/` (training rows, anchor conditions, KL-anchor replay rows) |
| `hierarchy/` | the hierarchy prompt | five roots of the `naive-rules-above` and `naive-hierarchy` prompts for seven judges; three judges' flat arms are their naive arms in `prompt-ablation/`, so name those roots beside `hierarchy` in `ruleforge data fetch` |
| `seeds/` | RuleForge's seed scenarios | `inputs/scenario_seeds.tar.zst`: 2,929 WildChat-1M conversations with gpt-oss-120b judge labels |

| | |
|---|---|
| Compact tier | every file of a root except its run records (`hydra/`) and the per-draw judge texts the goldens do not read |
| As recorded | files keep their recorded absolute paths and names, since scrubbing would break their digests |
| Re-scored roots | roots judged under a stricter label reading are published as `<root>-rescored-lenient_last_line`, each with a `label_replay.json` |

**Names in the recorded data.** The paper's prompts are `naive-rules-above`, `encouraged` and `forced`, the training prompt is `forced-grpo` and the hierarchy prompt is `naive-hierarchy`. The data keeps the names it was recorded under; `data/README.md` in the code repository maps them. The root `final-2026-09-luna-pop-a22af097-rescored-lenient_last_line` leaves out two condition directories the paper does not read, `gpt-5.6-luna/encouraged-grpo` and `gpt-5.6-luna/forced-grpo` under their recorded keys; its aggregate keeps their rows.

## Raw judge outputs (branch `site-examples`)

Every judge call behind the paper's figures and tables with its raw output: 2,518,000 calls in 365 gzip packs (10.9 GB), under `site-examples/b2507ca4e56d2/`. `site-examples/README.md` gives the format. `ruleforge data fetch` does not read this branch.

## Use

```bash
uv sync --no-default-groups --group dev --group viz --group sft   # in the code repository; no GPU required
export RULEFORGE_ARTIFACT_ROOT=/path/to/an/empty/directory
uv run --no-sync ruleforge data fetch                               # everything
uv run --no-sync ruleforge data fetch ruleset-size training          # some experiments, or single roots by name
uv run --no-sync ruleforge data verify --root "$RULEFORGE_ARTIFACT_ROOT"
uv run --no-sync ruleforge reproduce all rebuild --out /path/to/a/new/directory   # the eight goldens, each equal to its copy in results/
```

`docs/reproduce.md` and `docs/rerun.md` in the code repository have each experiment's render, rebuild and rerun commands. A fetched root is read as recorded, never extended: a rerun writes roots of its own.

## Licenses

| | |
|---|---|
| Our outputs | CC-BY-4.0, POLARIS Lab, Princeton University |
| Scenario texts | their sources' terms: WildChat (ODC-BY-1.0), Stress-Testing Model Specs (Apache-2.0), WeirdChat (MIT), the OpenAI Model Spec (CC0-1.0) |
| API judges' outputs | those providers' terms |

See `NOTICE` and `data/README.md` in the code repository.
