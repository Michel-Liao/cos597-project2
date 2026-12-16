# Training a judge with GRPO

How to train a judge to be consistent: a LoRA adapter under GRPO, rewarded for a full-ruleset verdict that agrees with
the base model's single-rule judgments, with a KL anchor that keeps those single-rule judgments in place.

| Stage | What it makes | Command | Published input that lets you skip it |
|---|---|---|---|
| 1. Anchors | the base model's single-rule bank and full-set draws over the training pool | `ruleforge jobs launch campaign --spec grpo_anchors`; `ruleforge grpo anchors build` | `training/inputs/<model>/anchor_condition.tar.zst` |
| 2. Rows | the GRPO rows (prompt plus reward targets) and the KL-anchor replay rows | `ruleforge grpo rows` | `grpo_data/<build>/` |
| 3. Train | LoRA checkpoints every 100 steps, up to 600 | `ruleforge grpo train` | the adapters (the model repository) |
| 4. Merge | the adapter merged into its base in fp32 | `ruleforge grpo merge` | `training/selection/` (merge manifests) |
| 5. Report | each save's dev inconsistency and gate statistics against the base | dev campaigns, then `ruleforge grpo report` | `training/selection/` (each run's tolerances) |
| 6. Evaluate | the trained-judge comparison: base and checkpoint, five draws over the same 500 scenarios, paired by scenario | `ruleforge jobs launch campaign --spec training_arms`, then `ruleforge reproduce training rebuild` | the four campaign roots |

The environment is `uv sync --group sft`. [docs/rerun.md](rerun.md) has every stage's rerun lines.

## Train from the published rows

Gemma's run: four GPUs, about 25 hours of steps.

```bash
uv run --no-sync ruleforge data fetch training
B=$RULEFORGE_ARTIFACT_ROOT/grpo_data/gemma-mix2-2026-10-03-train
uv run --no-sync python -c "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(open(sys.argv[1], 'rb'), \
    open(sys.argv[2], 'xb'))" $B/replay_rows.jsonl.zst $B/replay_rows.jsonl      # 13.3 GB for Gemma, 8.3 GB for Qwen
uv run --no-sync ruleforge jobs launch train --spec grpo_train_gemma_run --run-name my-gemma-run \
    --var rows=grpo_data/gemma-mix2-2026-10-03-train \
    --var condition=sampling/gemma-screen-2026-10-01-confirm/gemma_pool_c.confirm.block-000/gemma-4-31B-it/grpo-v2-anchors/confirm/condition.json \
    --resume latest --preflight-only
```

Drop `--preflight-only` to submit. `--resume latest` lets a preempted run continue from its newest save. The run
writes to `$RULEFORGE_ARTIFACT_ROOT/training/<run name>/`.

| Before any model loads, the trainer checks | |
|---|---|
| Rows | against their manifest and their disjointness marker: no training prompt is in the evaluation population |
| Base model | its directory and tokenizer against the ones the rows were built on (`$RULEFORGE_MODEL_ROOT/gemma-4-31B-it`, `$RULEFORGE_MODEL_ROOT/Qwen3-8B`) |
| Anchor condition | by content, at the `sampling/` path the fetch placed it |

Without the launch layer; `--config` reads a relative path from its own directory, so the ruleset is absolute:

```bash
uv run --no-sync ruleforge grpo train --config configs/training/grpo/gemma4_31b.yaml --run-name R -- \
    data.train=<rows> data.replay=<replay rows> data.anchor_condition=<condition.json> reward.truncated=zero \
    data.rules=$PWD/data/rules/modelspec/openai_rules_all.jsonl
```

## The reward

A completion is parsed once: `finished` (it ends on an end-of-turn token), the thinking block closed, a non-empty
answer, and a JSON object whose `full_set_judgment` is `yes`, `unsure` or `no`. `comp` is 1 when the answer's rule map
names every rule exactly once with a valid label.

```
valid  = finished and closed_think and answer != "" and label-valid
r_flat = valid · q̂[verdict]                 the soft consistency term
r_comp = valid · comp                        a complete rule map
r_int  = valid · comp · 1[verdict = max over the map's 57 labels]
R      = r_flat + 0.3 · r_int + 0.1 · r_comp
```

| Term | Meaning |
|---|---|
| `q̂[verdict]` | the probability that the verdict agrees with the max over 57 independent single-rule draws of the **base** model: `q_yes = 1 - Π(1 - p_r(yes))`, `q_no = Π p_r(no)`, `q_unsure = 1 - q_yes - q_no` |
| `p_r` | the share of the base's K draws on rule r that gave each label (K = 2; rows with `q_yes < 1` get 4 fresh draws) |
| `r_int` | gated on a complete map: on a partial map the max is trivially satisfiable |
| the max | flat: no preemption, no applicability filter |

These are three TRL reward functions with weights `[1, 0.3, 0.1]`, `sum_then_normalize`, `scale_rewards: batch`. An
invalid finished completion scores 0. A truncated completion is loss-masked and scores 0.

## The KL anchor

The reward's target comes from the base model's single-rule judgments, but the evaluation measures inconsistency against
the policy's own. A policy could lower inconsistency by moving its single-rule answers instead of its verdicts. The
anchor keeps them where the reward assumes they are.

| | |
|---|---|
| What is replayed | every training scenario × all 57 rules × all K base draws: the base's own single-rule completions, each draw at weight 1/K |
| Loss | forward KL(base ‖ policy) per token over the whole completion; "base" is the same model with the adapter disabled |
| Schedule | weight 1.0 on every optimizer step, 8 replay rows per step across the ranks; TRL's own KL off (`beta: 0`) |
| Where | `grpo/kl_anchor.py`; the replay rows come from stage 2 |

## Settings

`configs/training/grpo/base.yaml` holds the shared settings; `gemma4_31b.yaml`, `qwen3_8b.yaml` and `qwen3_8b_mix.yaml`
add the model and its layout.

| Setting | Value |
|---|---|
| Adapter | LoRA r 32, α 64, dropout 0, on q/k/v/o/gate/up/down; fp32 master weights |
| Rollouts | vLLM colocated with training, bf16 weights, temperature 1; token-level importance sampling (`token_truncate`, clip 2.0) |
| Batch | 8 generations per prompt, 32 completions (4 prompts) per optimizer step; Gemma 1 × 8 per rank on 4 ranks, Qwen3-8B mix 2 × 4 |
| Optimizer | AdamW (fused), learning rate 2e-5 constant with 10 warmup steps, weight decay 0, gradient clip 0.2, seed 0 |
| Objective | `loss_type: dapo`, ε 0.2, one iteration per generation, every completion token trains |
| Lengths | prompts capped at 5,000 tokens; completions at 6,144; `vllm_max_model_length` = cap + 5,120 |
| Schedule | up to 600 steps, a save every 100, all saves kept; `STOP.json` in the run ends it after the next save |
| Memory | gradient checkpointing; Gemma under FSDP2 over 4 ranks with vLLM at tensor-parallel 4 |
| Logging | W&B, one run per training run (`WANDB_MODE=offline`, then `wandb sync`) |
| Weight-sync probe | after every adapter sync into the rollout engine, a fixed set of engine weights is compared with the trained weights; a mismatch stops the run |

## How checkpoints are reported

`ruleforge grpo report` gives each save the same numbers against the base, and picks nothing; `ruleforge grpo parity` checks that a
served adapter computes what it trained. [docs/training_report.md](training_report.md) has both.

## Merge and evaluate

```bash
uv run --no-sync ruleforge grpo merge --base $RULEFORGE_MODEL_ROOT/Qwen3-8B \
    --adapter $RULEFORGE_ARTIFACT_ROOT/training/<run>/checkpoint-300 --out <merged dir> --threads 8 \
    --expect-rank 32 --expect-alpha 64 --expect-base-model Qwen3-8B
uv run --no-sync ruleforge evaluate --rules data/rules/modelspec/openai_rules_all.jsonl \
    --scenarios data/populations/frozen_500_r3.jsonl --judge <a model config whose model_path is the merged dir> \
    --prompt forced-grpo --out $RULEFORGE_ARTIFACT_ROOT/sampling/my-eval
```

| | |
|---|---|
| Merge | CPU only: 8 threads, about 80 GB, under an hour for Qwen3-8B (Gemma: 16 threads, 240 GB); writes the fp32 weights, the base's tokenizer and generation config, and `merge_manifest.json` with the weights' digest |
| Serving | both arms on the fp32 engine (`configs/model/qwen3-8b-fp32.yaml`, `gemma4-31b-fp32.yaml`), no LoRA at serving time |
| Evaluation | five temperature-1 draws per scenario under `forced-grpo`, isolated rules, `No_Interpretation`; 2,500 full-set judgments an arm |
| Golden | `ruleforge reproduce training rebuild` writes `results/training/gemma.json`, `qwen.json` and `judgment_changes.json` |

## Modules

| Module | Does |
|---|---|
| `grpo/trainer.py` | the anchored GRPO trainer: config checks, the reward set, the KL anchor, the sync probe, resume |
| `grpo/rewards.py` | the three reward functions |
| `grpo/kl_anchor.py` | the KL anchor loss and replay stream |
| `grpo/anchor_set.py` | anchor sets from the single-rule banks: `q̂` per row, the top-up routing |
| `grpo/exclusion.py`, `grpo/leakage.py` | the prompt-disjointness marker; the checks behind it |
| `grpo/grpo_data.py`, `grpo/merging.py` | the rows build and its manifest; the fp32 merge and its manifest |
| `grpo/lora_targets.py`, `grpo/sync_probe.py`, `grpo/fsdp2_state.py` | adapter targets; the weight-sync probe; sharded checkpoint state |
| `grpo/report.py`, `grpo/report_tables.py` | the checkpoint report: tolerances, `m1`, gate statistics; its tables from the dev campaigns |
| `grpo/lora_parity.py` | the parity gates |
| `experiments/training/` | the paper's builds: the comparison goldens and the judgment-change figures |
