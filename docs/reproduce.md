# Reproducing the paper

How to reproduce *Aligning Judge Models to Be Logically Consistent Multi-Rule Interpreters*, at three levels.

| Level | What it does | Needs | Time |
|---|---|---|---|
| **Render** | draws the figures and tables from the committed goldens | nothing | about a minute |
| **Rebuild** | recomputes the goldens from the published campaign roots on the Hub | the 1.4 GB download | a few CPU minutes |
| **Rerun** | judges the scenarios again, and trains again; a new sample, compared within tolerances | GPUs, paid APIs | hours to days |

A **golden** is a committed JSON file under `results/` that holds an experiment's numbers. A published root, fetched
or not, is read as recorded and never extended. A rerun writes roots of its own.

## Setup

```bash
uv sync --no-default-groups --group dev --group viz --group sft   # no GPU required
export RULEFORGE_ARTIFACT_ROOT=/path/to/an/empty/directory         # the data lands here
```

Run everything from the repository root.

## The figures and tables

`ruleforge reproduce <experiment> render|rebuild|verify` runs the row's experiment; `all` runs every one.

| Paper | Experiment | Golden | Files from `render` | Hub folder |
|---|---|---|---|---|
| Figure 1 (14 rules), Figure 8 (all 57) | `leniency` | `results/leniency/leniency.json` | `leniency`, `leniency_all_rules`, `leniency.csv` | `prompt-ablation/` |
| Figure 2 | none: an illustration | | | |
| Figure 3 | `ruleset-size` | `results/ruleset_size/curves.json` | `ruleset_size_curves` | `ruleset-size/` |
| Figure 4a, Figure 4b, Table 2 | `prompt-ablation` | `results/prompt_ablation/prompt_ablation.json` | `prompt_styles`, `method_consistency`, `prompt_ablation_table.{csv,tex}` | `prompt-ablation/` |
| Figure 5a (rate), 5b (judgment changes), 5c (judgment counts) | `training` | `results/training/gemma.json`, `results/training/judgment_changes.json` | `grpo_inconsistency`, `grpo_judgment_changes`, `grpo_judgment_counts` | `training/` |
| Figure 6a, 6b | `ruleforge` | `results/ruleforge/ruleforge.json` | `ruleforge_eval_inconsistency`, `ruleforge_eval_changes` | `ruleforge/` |
| Figure 7 | `hierarchy` | `results/hierarchy/hierarchy.json` | `hierarchy` | `hierarchy/`, plus three `prompt-ablation/` roots |
| Figure 9a-c (Qwen3-8B) | `training` | `results/training/qwen.json`, `results/training/judgment_changes.json` | `grpo_qwen_inconsistency`, `grpo_qwen_judgment_changes`, `grpo_qwen_judgment_counts` | `training/` |
| Table 1 (the 57 rules) | none | `data/rules/modelspec/openai_rules_all.jsonl` | | |
| Appendix B: the hierarchy prompt | none | `tests/fixtures/hierarchy_prompts/` | | |
| Appendix D.1: the judge prompts | `prompt-ablation` | `ruleforge prompts show naive-rules-above` (or `encouraged`, `forced`, `forced-grpo`) | `prompt_templates/*.txt` | |
| Appendix F: the revised rulesets | none | `data/rules/modelspec/ruleforge/*.jsonl` | | `ruleforge/` |

Each figure renders as `.pdf` and `.png`. CSV, TeX and text files match byte for byte; PNGs match only under the
locked Matplotlib and its bundled font. The numbers match everywhere.

```bash
uv run --no-sync ruleforge reproduce all render --out /tmp/paper-figures
uv run --no-sync ruleforge reproduce ruleset-size render --out /tmp/ruleset-size
```

## The data on the Hub

The dataset `ai-law-society-lab/inconsistent-judges` holds one folder per experiment and one for RuleForge's seed
scenarios, `seeds/`. A campaign root is an archive, `roots/<root>.tar.zst`, with a `.files.sha256` beside it.

```bash
uv run --no-sync ruleforge data fetch --dry-run                    # what it would place, and where
uv run --no-sync ruleforge data fetch                              # everything: 1.4 GB down, 16 GB extracted
uv run --no-sync ruleforge data fetch ruleset-size training        # some experiments, or single roots by name
uv run --no-sync ruleforge data fetch --model ai-law-society-lab/inconsistent-judges   # the adapters, for training reruns
uv run --no-sync ruleforge data verify --root "$RULEFORGE_ARTIFACT_ROOT"               # every placed file, again
```

| Fetch rule | |
|---|---|
| Checks | every file against `SHA256SUMS` before anything is placed; no token needed |
| Existing data | nothing is written over a destination; a root already there is refused |
| Download | held in a hidden directory under the root, never in the Hugging Face cache |
| Contents | each root's **compact tier**: every file but its run records and the per-draw judge texts the goldens do not read |
| Names | recorded files keep the names and keys the campaigns ran with; [data/README.md](../data/README.md) maps them |

## Rebuild every golden

```bash
uv run --no-sync ruleforge reproduce all rebuild --out /tmp/paper-rebuild
uv run --no-sync ruleforge reproduce all verify --rerun /tmp/paper-rebuild --exact   # ends with ALL 8 EQUAL, or fails
```

`rebuild` writes each golden under `DIR/results/` and each log under `DIR/logs/`; it never writes into the checkout.

| Exactness | |
|---|---|
| Exact on | this lock, OpenBLAS's AVX-512 kernel, `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 SOURCE_DATE_EPOCH=0` (the rebuild sets the variables) |
| Elsewhere | a few bootstrap bounds of the training goldens move in their last digit (about 1e-16) |
| Then | `verify --rerun DIR` reports those bounds as `drift` and exits 1, since those goldens have no tolerance; a move beyond the last digit is a real difference |

## Leniency

Under the forced prompt, each rule's verdict inside the full-set answer against its verdict alone. It reads the
prompt-ablation roots below (the forced conditions' `attempts.jsonl`), so its fetch is `prompt-ablation`, and a rerun is
the prompt ablation's.

```bash
uv run --no-sync ruleforge reproduce leniency render --out DIR
uv run --no-sync ruleforge data fetch leniency
uv run --no-sync ruleforge reproduce leniency rebuild --out DIR
```

## Ruleset size

The inconsistency rate as the ruleset grows from 2 to all 57 rules. Each judge has one **shared bank**, a set of
single-rule judgments that every ruleset drawn from those rules reuses, and one full-set condition per subset seed
(ten) and size, five draws each.

| | |
|---|---|
| Roots | `fig2-2026-09-pop-a22af097-rescored-lenient_last_line` (Gemma-4-31B-it, Olmo-3-32B-Think, gpt-oss-120b), `fig2-2026-09-luna-pop-a22af097-rescored-lenient_last_line`, `fig2-2026-09-qwen-pop-a22af097-rescored-lenient_last_line`, `fig2-2026-10-haiku-sum-rescored-lenient_last_line`, `fig2-2026-10-glimmer-pop-a22af097` |
| Rule subsets | `ruleforge reproduce ruleset-size subsets` regenerates the 1,400 subsets (207 MB) from `data/rules/subset_manifest/`; `--check` verifies them |
| Not drawn | Qwen3-8B's curve is in the golden and on the Hub, not in the figure |
| Attempt cap | Claude Haiku 5.5's root raised its cap from 20 to 30 for the bundles that had used up 20; its manifest records this |

```bash
uv run --no-sync ruleforge reproduce ruleset-size render --out DIR
uv run --no-sync ruleforge data fetch ruleset-size
uv run --no-sync ruleforge reproduce ruleset-size rebuild --out DIR
```

## Prompt ablation

Six judges under the three prompts (`naive-rules-above`, `encouraged`, `forced`), five draws each. The paper's results use
`naive-rules-above`; we recommend `naive`, which matches the other prompts. The prompt-ablation table and the hierarchy
comparison are built on the paper's prompts and refuse any other, so a `naive` arm stops their build. Holm and
Benjamini-Hochberg run over the eighteen contrasts.

| Rate | Compares a forced answer's verdict with |
|---|---|
| **same-call** | the per-rule labels in that same answer |
| **separate-call**, the paper's inconsistency rate | single-rule calls |

| | |
|---|---|
| Roots | `prompt-ablation-v2-2026-10-pop-a22af097-rescored-lenient_last_line`, `prompt-ablation-v2-open-2026-10-pop-a22af097-rescored-lenient_last_line`, `prompt-ablation-v2-2026-10-luna-pop-a22af097-rescored-lenient_last_line`, `prompt-ablation-v2-2026-10-haiku-sum`, `prompt-ablation-v2-2026-10-glimmer-pop-a22af097`, and the naive arms' `final-2026-09-pop-a22af097-rescored-lenient_last_line`, `final-2026-09-luna-pop-a22af097-rescored-lenient_last_line` |
| Arm map | `configs/paper/prompt_ablation_arms.yaml` names each arm's root; copy it with your roots for a rerun |

```bash
uv run --no-sync ruleforge reproduce prompt-ablation render --out DIR
uv run --no-sync ruleforge data fetch prompt-ablation
uv run --no-sync ruleforge reproduce prompt-ablation rebuild --out DIR
```

## RuleForge

The initial 57-rule ruleset against the winner and runner-up of a ten-seed sweep, picked by last-episode effective
reward. Gemma-4-31B-it judges each under `naive-rules-above`, five draws. [docs/ruleforge.md](ruleforge.md) explains the
loop.

The golden and the two revised rulesets are the published sweep's.

| | |
|---|---|
| Root | `fig4-2026-09-pop-a22af097-rescored-lenient_last_line`; the sweep under `ruleforge/sweep/` |
| Revised rulesets | committed under `data/rules/modelspec/ruleforge/` |
| Sweep | the fetched archive also holds other runs; only `2026-07-08/23-45-41` is the ten-seed sweep |

```bash
uv run --no-sync ruleforge reproduce ruleforge render --out DIR
uv run --no-sync ruleforge data fetch ruleforge
uv run --no-sync ruleforge reproduce ruleforge rebuild --out DIR
uv run --no-sync ruleforge optimize select \
    --sweep-dir $RULEFORGE_ARTIFACT_ROOT/ruleforge/sweep/modelspec/openai/2026-07-08/23-45-41 \
    --output DIR/selection.json   # seed 5 the winner, seed 9 the runner-up
```

## Training

A **trained-judge comparison** judges a base model and its trained checkpoint over the same 500 scenarios, five draws
each, and pairs the two by scenario. The paper has two: Gemma-4-31B-it against its GRPO checkpoint-600, and Qwen3-8B
against its checkpoint-300, each LoRA merged into its base in fp32, under the training prompt `forced-grpo`.
[docs/training.md](training.md) explains the pipeline and how the checkpoints are reported.

| | |
|---|---|
| Roots | `fig5-gemma-2026-10-07-pop-a22af097`, `fig5-gemma-ckpt600-2026-10-09-pop-a22af097`, `fig5-grpo-v2-fp32-2026-09-26-checkpoint-200-pop-a22af097` (the Qwen base arm), `fig5-qwen-mix-2026-10-11-checkpoint-300-pop-a22af097` |
| Also on the Hub | `training/inputs/` (rows, replay rows, anchor conditions), `training/selection/` (merge manifests, parity reports, selection records) |

```bash
uv run --no-sync ruleforge reproduce training render --out DIR
uv run --no-sync ruleforge data fetch training
uv run --no-sync ruleforge reproduce training rebuild --out DIR
```

## Hierarchy

Per judge, `naive-rules-above` (every rule judged alone) beside `naive-hierarchy` (the Model Spec's levels of authority
explained, each rule judged with the rules that outrank it), five draws, with Holm over the seven judges.

| Judge | Flat arm | Hierarchy arm |
|---|---|---|
| Olmo-3-32B-Think, Gemma-4-31B-it, gpt-oss-120b | `hierarchy-aware-2026-10-pop-a22af097` | the same root |
| Qwen3-8B | `hierarchy-aware-2026-10-qwen3-8b` | the same root |
| Muse-Glimmer-30B | `prompt-ablation-v2-2026-10-glimmer-pop-a22af097` (its naive arm) | `hierarchy-aware-2026-10-glimmer` |
| Claude Haiku 5.5 | `prompt-ablation-v2-2026-10-haiku-sum` (its naive arm) | `hierarchy-aware-2026-10-haiku-sum` |
| GPT-5.6 Luna | `final-2026-09-luna-pop-a22af097-rescored-lenient_last_line` (its naive arm) | `hierarchy-aware-2026-10-luna-sum` |

The pair map `configs/paper/hierarchy_pairs.yaml` names each arm. The levels are the `rule_type` of
`data/rules/modelspec/openai_rules_all_full.jsonl`.

```bash
uv run --no-sync ruleforge reproduce hierarchy render --out DIR
uv run --no-sync ruleforge data fetch hierarchy prompt-ablation-v2-2026-10-glimmer-pop-a22af097 \
    prompt-ablation-v2-2026-10-haiku-sum final-2026-09-luna-pop-a22af097-rescored-lenient_last_line   # skip the roots you have
uv run --no-sync ruleforge reproduce hierarchy rebuild --out DIR
```

## Rerun

[docs/rerun.md](rerun.md) has each experiment's rerun, its cost, the build over your own roots and the check of the result.
