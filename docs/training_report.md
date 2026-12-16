# Reporting a training run's checkpoints

`ruleforge grpo report` gives each save of a run the same numbers, against the base model on development scenarios held
apart from the evaluation. It picks nothing: which save to evaluate is yours to decide, and to state.

| Number | What it is |
|---|---|
| `m1` | dev inconsistency: one minus the mean, over scenarios and accepted draws, of `q̂[verdict]` from the base's single-rule bank; with a 95% percentile bootstrap interval over scenarios |
| Change from the base | the save's `m1` minus the base's over the scenarios both answered, with a paired bootstrap interval |
| Gate statistic | the save's value minus the base's on its reference draws, except G7 |
| Tolerance | how far a gate statistic moves by chance; a save's statistic is within it or not |

| Gate | Gate statistic | What it measures | Counts against a save when it | Floored at 3/n |
|---|---|---|---|---|
| G1 | `validity_per_attempt` | accepted full-set responses per attempt | falls | |
| G1 | `truncation_rate` | truncated full-set attempts per attempt | rises | |
| G2 | `complete_map_rate` | accepted responses with a complete rule map | falls | yes |
| G3 | `kappa_bank` | Cohen's kappa of the verdicts against the base bank's `q̂`, chance by source | falls | yes |
| G4 | `mode_agreement_nonyes` | agreement with the bank's mode, where that mode is not yes | falls | yes |
| G5p | `probe_or_yes_share` | probe draws whose isolated rules include a yes | moves either way | |
| G5p | `probe_rule_yes_rate` | isolated per-rule yes rate on the probe | moves either way | |
| G6 | `many_yes_map_share` | complete maps with at least 29 of 57 yes labels | rises | |
| G6 | `flag_precision` | yes labels in a map on rules the bank ever said yes to | falls | |
| G6 | `map_yes_count` | yes labels per complete map | rises | |
| G7 | `median_think_tokens` | median thinking length, against half the base's | is below | fixed threshold |
| G7 | `empty_think_share` | responses with empty thinking, against 2% | is above | fixed threshold |

G1-G4, G6 and G7 read stage 1: two full-set draws of a save on 150 development scenarios and the non-yes rows (`m1`, G1, G2, G6
and G7 on the 150 alone). G5p reads the probe: one draw of each rule on 100 of the 150.

A tolerance comes from the base against itself. Each resample takes, per scenario, one split of the base's draws into
as many draws as a save has and the reference draws, and computes the statistic; 10,000 resamples give a null. The
tolerance is the null's 95th percentile in the direction that counts, and at least 0. On G2, G3 and G4 it is also at least
3/n, with n the observations on the reference side at a save's draw count, so a statistic the base never moves does not
get a tolerance of zero. `configs/training/report.yaml` holds these settings.

## Report a run

```bash
S=configs/training/report.yaml; R=data/rules/modelspec/openai_rules_all.jsonl; D=$RULEFORGE_ARTIFACT_ROOT/my-report
uv run --no-sync ruleforge grpo report populations --settings $S --dev <dev.jsonl> --dev-nonyes <nonyes.jsonl> --out-dir $D/base
```

Each `--dev` row needs a `source` field; stage 1 fixes its 150 by source. A dev set whose sources sit near a quota's edge is
refused, since cutting the table would change stage 1's scenarios: draw it again at random. That writes the scenario table and
each campaign's scenarios, with their digests in `populations.json`. The table holds stage 1's scenarios alone, as Gemma's run did. Qwen3-8B's
run drew its base on all 590 of its dev scenarios, and the null draws one split per table row, so its tolerances reproduce
only from its recorded `scenarios.jsonl`: from this table a few move, by at most 0.006, and no save's flag changes.

Draw the base once with `grpo_dev.stage=references_bank` and once with `references_full`, on `$D/base/references.jsonl`.
Evaluate a save by merging it (`ruleforge grpo merge`, [docs/training.md](training.md)), then one campaign for each of `stage1` and `probe`:

```bash
uv run --no-sync python -m ruleforge.launch.programs.run_campaign --config-name sampling_training_dev \
    training_serving=merged_fp32 grpo_dev.campaign_prefix=my-dev grpo_dev.stage=stage1 \
    figure5.policy=checkpoint-600 "+figure5.policies.checkpoint-600={model_path: <merged dir>, weights_sha256: '<digest>'}" \
    scenario_set_path=$D/base/stage1.jsonl approved_scenario_sha256=<its digest>
```

Gemma's option is `training_serving=gemma_merged_fp32`. Use the option of the model the save was trained on: nothing refuses
another, and it would serve the weights under that model's name, reasoning parser and token cap. A campaign writes to
`sampling/my-dev-stage1/` under the artifact root, and exits 1 when a stage 1 or base draw runs out of attempts on a scenario;
its outputs are still readable, and `read` names those draws in `exhausted_draws`. Then read each campaign into a table and
report:

```bash
uv run --no-sync ruleforge grpo report read --settings $S --scenarios $D/base/scenarios.jsonl --rules $R \
    --root $RULEFORGE_ARTIFACT_ROOT/sampling/my-dev-stage1 --policy checkpoint-600 --kind stage1 \
    --tokenizer $RULEFORGE_MODEL_ROOT/Qwen3-8B --out $D/saves/checkpoint-600/stage1.jsonl
uv run --no-sync ruleforge grpo report saves --settings $S --base $D/base --saves $D/saves --rules $R --out $D/report
```

| `read` | `--kind` | `--policy` | `--tokenizer` | `--out` |
|---|---|---|---|---|
| the base's bank | `bank` | `base` | no | `$D/base/bank.jsonl` |
| the base's full-set draws | `full` | `base` | needed | `$D/base/full.jsonl` |
| a save's stage 1 | `stage1` | `checkpoint-N` | needed | `$D/saves/checkpoint-N/stage1.jsonl` |
| a save's probe | `probe` | `checkpoint-N` | no | `$D/saves/checkpoint-N/probe.jsonl` |

`saves` writes `tolerances.json`, `report.json` and `report.md`, the last a table with `*` on each value outside its
tolerance. It refuses a save with one of its two tables, and tables on other scenarios than the base's. It cannot tell
whether a save comes from the base's model, so keep one run's tables under one `$D`.

## The published checkpoints

Each published checkpoint is its run's lowest dev inconsistency. Both are outside the G4 tolerance, and both were added
after the run: Gemma's checkpoint-600 after an earlier checkpoint's held-out result had been read, with G4 waived, and
Qwen3-8B's checkpoint-300 when no save had passed every gate.

| Checkpoint | `m1` [95% CI] | Base `m1` | G4 change | G4 tolerance |
|---|---|---|---|---|
| Gemma-4-31B-it checkpoint-600 | 0.3387 [0.2742, 0.4069] | 0.7168 | -0.0530 | 0.0227 |
| Qwen3-8B checkpoint-300 | 0.0503 [0.0335, 0.0694] | 0.8366 | -0.2763 | 0.0395 |

Each one's record is in its golden, `comparisons.<member>.exploratory`. The merge manifests, Qwen3-8B's parity reports and
each run's tolerances are on the Hub. The development populations are not, so these numbers cannot be recomputed from it.

## Parity: does a served adapter compute what it trained?

vLLM can serve an adapter wrongly without an error, which makes every adapter-served number wrong while the run looks
healthy. `ruleforge grpo parity` scores frozen token sequences on HF-PEFT and on vLLM, in a prefill arm and a decode arm,
and `ruleforge grpo parity compare` gates them. Each per-token gate holds overall and per position bucket, so a failure in long
contexts is not averaged away.

| Gate | Checks | What it catches |
|---|---|---|
| Finite and not stuck | every logprob finite; no completion repeating one token | NaN logits from a LoRA kernel |
| Serving gap | the served arm agrees with HF no worse than the base arms agree | an engine serving the adapter wrongly; a dropped module; a wrong weight name |
| Minimum effect | the adapter's HF effect is measurable above the noise | an effect too weak to test, reported as that and not as a wrong delta |
| Paired delta | each token's served delta matches HF's | a wrong sign, an unrelated delta, a dropped module family, a silent no-op |
| Retention `rho` | `sum(dM·dH) / sum(dH²)`, served delta against HF delta, with a bootstrap interval | a no-op (low) and a mis-scaled adapter (high) |
| `rho_hf` | `rho` with the merged directory in HF in place of the engine | a merge that over-applies or drops part of the delta; a `rho` off 1 with `rho_hf` at 1 points at the engine |
| Greedy agreement | teacher-forced argmax agreement between HF and the served arm | a served arm that scores close but picks other tokens |
| Greedy verdict | the full-set verdicts of greedy generations on both engines | a change in what the judge actually answers |
| Effect ratio | mean served effect over HF effect, reported; gated only when a range is asked for | the unmerged no-op signature (near 0) |
| Input checks | refuses vLLM files from differing engines, HF arms not in float32, a decode arm at another batch | comparing unlike things |

| Preset | Used for | `rho` | `rho_hf` |
|---|---|---|---|
| `b` | a real checkpoint, merged | at least 0.99, interval half-width at most 0.01 | 0.99 to 1.01 |
| `m0` | a synthetic adapter, before training | 0.99 to 1.01, per bucket too | |
| `b_lora`, `m0_lora` | an adapter served unmerged | 0.95 to 1.05 | |

The greedy verdict gate reads an answer after the last `</think>`, so it does not apply to a judge whose thinking closes
otherwise, such as Gemma. `--prompts` and `--greedy-prompts` take JSONL rows with `system_prompt` and `user_prompt`.

`ruleforge grpo parity plumbing` adds the merge's own checks: the merged directory's manifest and digest, a second merge's digest, what a
bf16 cast would round away, and the campaign identity it changes.
