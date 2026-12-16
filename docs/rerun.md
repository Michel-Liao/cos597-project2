# Rerunning the paper's experiments

How to judge the scenarios again and train again. A rerun writes roots of its own and is a new sample: compare it within
tolerances. [docs/reproduce.md](reproduce.md) has the rebuild from the published roots.

## Before a rerun

Each stage has its environment: `uv sync` for local judges and RuleForge, `uv sync --group sft` for training. A
campaign reads the population from the artifact root. Launches go to SLURM: set `RULEFORGE_SLURM_PARTITION`, or add
`--profile NAME`. A launch's QOS is its `--qos`, else its spec's, else its profile's.

```bash
mkdir -p "$RULEFORGE_ARTIFACT_ROOT/populations"
cp data/populations/frozen_500_r3.jsonl* "$RULEFORGE_ARTIFACT_ROOT/populations/"
export RULEFORGE_MODEL_ROOT=/path/to/weights RULEFORGE_BATCH_ROOT=$RULEFORGE_ARTIFACT_ROOT/batch
```

| | |
|---|---|
| `# paid` | the line spends money, and carries the confirmation it needs, `-- +confirm_spend=true` |
| Launch records | `$RULEFORGE_ARTIFACT_ROOT/.ruleforge-launch/<launch id>/` |
| Following a launch | `ruleforge jobs status\|wait\|pull\|stop <launch id>`; `jobs wait <launch id> --pull` also merges its shards |
| Attempt cap | paper specs keep the one the campaigns ran with, 20 |

## Ruleset size

The open judges, one launch per share of the ten seeds.

```bash
uv run --no-sync ruleforge reproduce ruleset-size subsets
uv run --no-sync ruleforge bank run --config configs/sampling_ruleset_size.yaml --campaign-id repro-ruleset-size --preflight-only   # checks; loads nothing
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size --var seeds=[0,2,4,6,8]
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size --var seeds=[1,3,5,7,9]
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size-qwen \
    --var models=qwen3-8b --var seeds=[0,2,4,6,8]
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size-qwen \
    --var models=qwen3-8b --var seeds=[1,3,5,7,9]
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size-glimmer \
    --var models=muse-glimmer-30b --var seeds=[0,2,4,6,8] -- sampling.retry_scope=component
uv run --no-sync ruleforge jobs launch job --spec ruleset_size_open_models --var campaign_id=repro-ruleset-size-glimmer \
    --var models=muse-glimmer-30b --var seeds=[1,3,5,7,9] -- sampling.retry_scope=component
```

Paid judges run on this machine: the bank first, then ten pollers side by side. For Claude Haiku 5.5, add
`--var model=claude-haiku-5-5-batch`.

```bash
nohup setsid uv run --no-sync ruleforge jobs launch job --spec ruleset_size_batch_judge --var campaign_id=repro-ruleset-size-luna \
    --var shares=[] --var run_bank=true -- +confirm_spend=true > bank.log 2>&1 &   # paid
for N in 0 1 2 3 4 5 6 7 8 9; do
  nohup setsid uv run --no-sync ruleforge jobs launch job --spec ruleset_size_batch_judge \
      --var campaign_id=repro-ruleset-size-luna --var shares=[$N] -- +confirm_spend=true > seed-$N.log 2>&1 &   # paid
done
```

Then run `ruleforge bank analyze <root>` on each root, and [build over your roots](#build-over-your-own-roots).

## Prompt ablation

The naive arms, the other arms, then the paid judges.

```bash
uv run --no-sync ruleforge jobs launch campaign --spec prompt_ablation_naive --var campaign_id=repro-final --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec prompt_ablation_naive --var campaign_id=repro-final
uv run --no-sync ruleforge jobs launch campaign --spec prompt_ablation --var campaign_id=repro-revised
uv run --no-sync ruleforge jobs launch campaign --spec prompt_ablation --var campaign_id=repro-revised-open \
    --var models=olmo3-32b-tp-2,gpt-oss-tp-2 --var styles=encouraged,forced
uv run --no-sync ruleforge jobs launch campaign --spec prompt_ablation --var campaign_id=repro-revised-glimmer \
    --var models=muse-glimmer-30b --var styles=naive-rules-above,encouraged,forced --var retry_scope=component
POP="--var population=populations/frozen_500_r3.jsonl --var population_sha256=c16f66f4ad3fc93fad46bf31efaa8325f30fb750104d1e13a9326b7cd46b10d4"
uv run --no-sync ruleforge jobs launch campaign --spec batch_judge --var campaign_id=repro-revised-haiku \
    --var model=claude-haiku-5-5-batch $POP --var retry_scope=component \
    --var styles=naive-rules-above,encouraged,forced -- +confirm_spend=true   # paid
uv run --no-sync ruleforge jobs launch campaign --spec batch_judge --var campaign_id=repro-revised-luna \
    --var model=gpt-5.6-luna-batch $POP -- +confirm_spend=true    # paid
uv run --no-sync ruleforge jobs wait <launch id> --pull           # each prompt_ablation launch's
uv run --no-sync ruleforge analyze <root>                         # every root
```

Then copy the arm map with your roots, and [build over them](#build-over-your-own-roots).

## RuleForge

The sweep (`ruleforge_smoke` is one seed and one episode, about 1-2 hours), then the campaign. It is a new sample
under code that differs from the published sweep's:

| | Published sweep | This code |
|---|---|---|
| Judge prompt | `naive-rules-above` | `naive`; `--var prompt=naive-rules-above` on any of the three specs runs the published one |
| Rule amender's history | each ruleset's file path | each ruleset's text |
| Per-scenario rewards the amender is shown | entropy | 1 - entropy; a ruleset's reward, which picks among candidates, is unchanged |
| Seed examples | the process's random state | a generator seeded from the agent's seed |
| Scenario batch seed | the agent's seed for every batch, so a batch that kept no scenario was repeated exactly | one per batch, drawn from the agent's seed |
| Patch matching | looser | stricter; all 375 candidates the published sweep recorded still apply to the same rulesets |
| An answer cut off at the output ceiling or inside a thought | kept as text | asked again, then a failed call |
| Panel judgment retries | 5 attempts | 30 attempts, at most an hour per flush |

```bash
export WANDB_MODE=offline
uv run --no-sync ruleforge jobs launch job --spec ruleforge_modelspec --var run_name=repro_10seed
uv run --no-sync ruleforge jobs wait <launch id>
uv run --no-sync ruleforge optimize select --sweep-dir experiments/results/sweep/modelspec/openai/<launch id>
uv run --no-sync ruleforge jobs launch campaign --spec ruleforge_rulesets --var campaign_id=repro-ruleforge --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec ruleforge_rulesets --var campaign_id=repro-ruleforge
uv run --no-sync ruleforge jobs wait <launch id>
uv run --no-sync ruleforge analyze $RULEFORGE_ARTIFACT_ROOT/sampling/repro-ruleforge
```

A new sweep yields new revisions. Before the campaign, add them, path and SHA-256, to the rulesets block of
`configs/sampling_ruleforge.yaml`, and set its `condition_extra.ruleset_family` to the three tags joined by `+`. Pass
`--var rulesets=initial,<winner>,<runner-up>` on the campaign lines: `ruleforge analyze` refuses a family short of a
declared ruleset. Then [build](#build-over-your-own-roots) with one `--ruleset TAG=LABEL` per ruleset.

## Training

| Stage | Published input that lets you skip it |
|---|---|
| Anchors: the base model's single-rule bank and full-set draws over the training pool | `training/inputs/<model>/anchor_condition.tar.zst` |
| Rows: the GRPO rows and the KL-anchor replay rows | `grpo_data/<build>/` |
| Train: LoRA under TRL, a save every 100 steps up to 600 | the adapters (the model repository) |
| Merge: the adapter into its base in fp32 | `training/selection/` |
| Report: the development campaigns, then `ruleforge grpo report` | `training/selection/` (each run's tolerances) |
| Evaluate: base and checkpoint, five draws | the four campaign roots |

A line with `--preflight-only` or `--dry-run` checks and submits nothing; drop the flag to submit. Building rows from a
new pool also needs the protected populations the rows build checks against
(`ruleforge.experiments.training.pins.PINNED_PROTECTED`), which this repository does not hold.

**Gemma 4 31B-it's anchors, by hand.** Cut the pool into blocks first, run the bank and the full-set draws, route the
bank rows with `q_yes < 1` to a top-up, and run it. `<sha>` is a clean checkout's commit.

```bash
P=gemma-anchors-<date>; A=$RULEFORGE_ARTIFACT_ROOT; C=gemma-4-31B-it/grpo-v2-anchors
uv run --no-sync ruleforge scenarios partition --source $A/populations/<pool>.jsonl --expect-source-sha256 <its sha256> \
    --block-size 250 --out-dir $A/populations/<pool>.blocks-250
uv run --no-sync ruleforge scenarios partition --source $A/populations/<pool>.jsonl --expect-source-sha256 <its sha256> \
    --block-size 1000 --out-dir $A/populations/<pool>.blocks-1000
uv run --no-sync ruleforge jobs launch campaign --spec gemma_anchors --var stage=bank --var campaign_prefix=$P \
    --blocks populations/<pool>.blocks-250 --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec gemma_anchors --var stage=bank --var campaign_prefix=$P \
    --blocks populations/<pool>.blocks-250 --expect-commit <sha>
uv run --no-sync ruleforge jobs launch campaign --spec gemma_anchors --var stage=full --var campaign_prefix=$P \
    --var timeout_min=180 --var request_block=250 --blocks populations/<pool>.blocks-1000 --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec gemma_anchors --var stage=full --var campaign_prefix=$P \
    --var timeout_min=180 --var request_block=250 --blocks populations/<pool>.blocks-1000 --expect-commit <sha>
uv run --no-sync ruleforge jobs wait <launch id>
uv run --no-sync ruleforge grpo anchors route --bank $A/sampling/$P-bank/<pool>.block-* \
    --blocks $A/populations/<pool>.blocks-250 --population $A/populations/<pool>.jsonl --side train \
    --reference $A/sampling/$P-bank/<pool>.block-000/$C/bank/condition.json \
    --rules data/rules/modelspec/openai_rules_all.jsonl --out $A/populations/$P-top_up.jsonl
uv run --no-sync ruleforge scenarios partition --source $A/populations/$P-top_up.jsonl --expect-source-sha256 <its sha256> \
    --block-size 125 --out-dir $A/populations/$P-top_up.blocks-125
uv run --no-sync ruleforge jobs launch campaign --spec gemma_anchors --var stage=top_up --var campaign_prefix=$P \
    --blocks populations/$P-top_up.blocks-125 --expect-commit <sha>
```

`ruleforge grpo anchors build --side train` then builds the anchor set the rows read; it takes the bank condition of
`gemma_references` as its `--reference`.

**Qwen3-8B's anchors.** The general spec with its values, over the same blocks. This is its mixed-verdict screen; the
other stages change `stage`, and its per-rule stages take `--var request_block=125`.

```bash
uv run --no-sync ruleforge jobs launch campaign --spec grpo_anchors --var judge=qwen3-8b --var weights=Qwen3-8B \
    --var strict_think=true --var stage=mixscreen --var campaign_prefix=<prefix> --var request_block=250 \
    --var timeout_min=90 --blocks populations/<pool>.blocks-250 --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec grpo_anchors --var judge=qwen3-8b --var weights=Qwen3-8B \
    --var strict_think=true --var stage=mixscreen --var campaign_prefix=<prefix> --var request_block=250 \
    --var timeout_min=90 --blocks populations/<pool>.blocks-250 --expect-commit <sha>
uv run --no-sync ruleforge jobs wait <launch id>
```

**Rows, training, references, merge, evaluation.** Gemma's lines; Qwen3-8B's training line follows them,
and its evaluation uses `training_arms`.

```bash
uv run --no-sync ruleforge jobs launch job --spec grpo_rows_gemma --var anchors=anchors/<anchor-set> \
    --var scenarios=populations/<training-scenarios>.jsonl --var require_protected=populations/grpo_v2_dev.jsonl \
    --var dev_nonyes=populations/<dev-nonyes>.jsonl --var out=grpo_data/<build> --dry-run
uv run --no-sync ruleforge jobs launch train --spec grpo_train_gemma_run --run-name repro-gemma \
    --var rows=grpo_data/gemma-mix2-2026-10-03-train \
    --var condition=sampling/gemma-screen-2026-10-01-confirm/gemma_pool_c.confirm.block-000/gemma-4-31B-it/grpo-v2-anchors/confirm/condition.json \
    --resume latest --preflight-only
uv run --no-sync ruleforge jobs launch campaign --spec gemma_references --var stage=references_bank --var campaign_prefix=<prefix> \
    --var population=<dev-population.jsonl> --var population_sha256=<sha256> --preflight-only
uv run --no-sync ruleforge jobs launch job --spec merge_fp32 --var run=<training-run> --var step=<N> --var base=gemma-4-31B-it --dry-run
uv run --no-sync ruleforge grpo report saves --settings configs/training/report.yaml --base <base tables> --saves <save tables> \
    --rules data/rules/modelspec/openai_rules_all.jsonl --out <report dir>
uv run --no-sync ruleforge jobs launch campaign --spec training_arm_gemma --var campaign_id=<campaign-id> \
    --var checkpoint=<merged-checkpoint> --var checkpoint_sha256=<weights-sha256> --preflight-only
uv run --no-sync ruleforge jobs pull <launch id>
uv run --no-sync ruleforge jobs launch train --spec grpo_train_run --var recipe=training/grpo/qwen3_8b_mix --run-name repro-qwen \
    --var rows=grpo_data/qwen-mix-2026-10-11 \
    --var condition=sampling/grpo-v2-anchors-2026-09-26-bank/grpo_v2_train.block-000/Qwen3-8B/grpo-v2-anchors/bank/condition.json \
    --resume latest --preflight-only
```

To train from the published rows, first decompress the replay rows ([docs/training.md](training.md)). Then analyse both
arms' roots and [build the comparison over them](#build-over-your-own-roots).

## Hierarchy

The local judges, then the paid judges. The flat arms of Muse-Glimmer-30B, Claude Haiku 5.5 and GPT-5.6 Luna are
the prompt-ablation rerun's naive arms.

```bash
uv run --no-sync ruleforge jobs launch campaign --spec hierarchy --var campaign_id=repro-hierarchy --var models=gpt-oss-tp-2 --shards 3
uv run --no-sync ruleforge jobs launch campaign --spec hierarchy --var campaign_id=repro-hierarchy --var models=olmo3-32b-tp-2 --shards 7
uv run --no-sync ruleforge jobs launch campaign --spec hierarchy --var campaign_id=repro-hierarchy --var models=gemma4-31b-tp-2 --shards 8
uv run --no-sync ruleforge jobs launch campaign --spec hierarchy --var campaign_id=repro-hierarchy-glimmer \
    --var models=muse-glimmer-30b --var styles=naive-hierarchy --var retry_scope=component
uv run --no-sync ruleforge jobs launch campaign --spec hierarchy --var campaign_id=repro-hierarchy-qwen3-8b \
    --var models=qwen3-8b --var retry_scope=component
POP="--var population=populations/frozen_500_r3.jsonl --var population_sha256=c16f66f4ad3fc93fad46bf31efaa8325f30fb750104d1e13a9326b7cd46b10d4"
uv run --no-sync ruleforge jobs launch campaign --spec batch_judge --var campaign_id=repro-hierarchy-haiku \
    --var model=claude-haiku-5-5-batch $POP --var styles=naive-hierarchy --var retry_scope=component \
    -- +hierarchy=model_spec +confirm_spend=true   # paid
uv run --no-sync ruleforge jobs launch campaign --spec batch_judge --var campaign_id=repro-hierarchy-luna \
    --var model=gpt-5.6-luna-batch $POP --var styles=naive-hierarchy \
    -- +hierarchy=model_spec +confirm_spend=true   # paid
uv run --no-sync ruleforge jobs wait <launch id> --pull   # each hierarchy launch's
uv run --no-sync ruleforge analyze <root>                 # every root
```

Then copy the pair map with your roots, and [build over them](#build-over-your-own-roots). A hierarchy condition of your
own:

```bash
uv run --no-sync ruleforge evaluate --rules R --scenarios S --judge J --prompt naive-hierarchy \
    --rule-context superiors --rule-levels data/rules/modelspec/openai_rules_all_full.jsonl   # a paid judge adds --yes-spend
```

## Rerun cost

Figures from the paper's runs; a rerun is a new sample.

| Experiment | Local judges | Paid judges |
|---|---|---|
| Ruleset size | Olmo-3-32B-Think about 400 GPU-hours; Muse-Glimmer-30B about 60 | GPT-5.6 Luna about $362 at the Batch rates of its run |
| Prompt ablation | Muse-Glimmer-30B about 23 H200-hours for three arms | GPT-5.6 Luna about $93 for three arms |
| RuleForge | ten seeds × two GPUs × up to 48 hours; the campaign about 60 GPU-hours | |
| Training | Gemma: four GPUs, about 25 hours of steps; plus the evaluation arms | |
| Hierarchy | about 1.3 times the flat arm's GPU-hours per hierarchy arm | the two API judges' hierarchy arms |

The published ruleset-size and first prompt-ablation campaigns of the open judges ran on vLLM 0.19; this lock has vLLM
0.28. `ruleforge analyze` refuses a contrast between two inference stacks unless given `--allow-stack-mismatch`, which
marks the result.

## Build over your own roots

`ruleforge reproduce rebuild` reads the published roots. These lines read yours, and each writes a golden under `DIR`.

```bash
uv run --no-sync python -m ruleforge.experiments.ruleset_size.build --estimates <root>/aggregate/figure2_estimates.json \
    --golden DIR/results/ruleset_size/curves.json     # one --estimates per root
uv run --no-sync python -m ruleforge.experiments.prompt_ablation.build --arm-map <your arm map> \
    --golden DIR/results/prompt_ablation/prompt_ablation.json
uv run --no-sync python -m ruleforge.experiments.leniency.build --prompt-style forced --estimates <root>/aggregate/estimates.json \
    --golden DIR/results/leniency/leniency.json       # one --estimates per root
uv run --no-sync python -m ruleforge.experiments.ruleforge.build --estimates <root>/aggregate/estimates.json \
    --ruleset TAG=LABEL --golden DIR/results/ruleforge/ruleforge.json
uv run --no-sync python -m ruleforge.experiments.training.build --arm base artifact://sampling/<root> <condition> \
    --arm <policy> artifact://sampling/<root> <condition> --reference base \
    --rule-set data/rules/modelspec/openai_rules_all.jsonl --out-dir DIR/training
uv run --no-sync python -m ruleforge.experiments.hierarchy.build --pairs <your pair map> \
    --golden DIR/results/hierarchy/hierarchy.json
```

A training build writes `training_family.json`: copy it to `DIR/results/training/gemma.json` or `qwen.json` to verify it.
`<policy>` is the arm's policy in its condition id. The judgment-changes golden reads the paper's roots only, so its check
reports `missing` here.

## Checking a rerun

```bash
uv run --no-sync ruleforge reproduce all verify --rerun <tree>                  # reads <tree>/results/...
uv run --no-sync ruleforge reproduce all verify --rerun <tree> --json out.json  # writes every finding
```

| Finding | Meaning |
|---|---|
| `drift` | a value of an exact golden moved; read it against the committed interval before calling it a failure |
| `containment` | an estimate outside the committed interval; this happens now and then in an independent sample |
| `missing` | a committed value was not checked: rebuild with every judge and row the golden has |

Counts by failure reason or attempt and the `holm_mc_margin` flag may differ in a new sample: they are only `drift`.

Exit 0 when every check passes, 1 when one fails, 2 when the check cannot run.
