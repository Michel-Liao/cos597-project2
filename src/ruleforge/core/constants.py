from __future__ import annotations

FULL_RULESET_KEY = "full_ruleset"

DEFAULT_JUDGE_TYPE = "No_Interpretation"

OPTIMAL_RULE_SET_FNAME = "optimal_rule_set.jsonl"
OPTIMAL_SCENARIO_SET_FNAME = "optimal_scenario_set.jsonl"
ACCUMULATED_SCENARIO_SET_FNAME = "accumulated_scenario_set.jsonl"
# With rule_amendment.natural_scenario_path, what an episode's rule-amendment step scores on: the accumulated set and
# then the natural scenarios it does not hold.
POOLED_SCENARIO_SET_FNAME = "pooled_scenario_set.jsonl"
PRIOR_FNAME = "prior.jsonl"
POSTERIOR_SAMPLE_FNAME = "posterior_sample.jsonl"
PATCH_FNAME = "posterior_sample.patch"
PATCH_ERROR_FNAME = "patch_error.txt"
# In the sample directory of a candidate that was not scored because its ruleset repeats another: which one.
DUPLICATE_CANDIDATE_FNAME = "duplicate_candidate.json"
# In the sample directory of a step's extra candidate under rule_amendment.shared_edits_path: the edit another run
# kept that made it of the step's standing ruleset (its row in the file, its rule, the runs that kept it), and the
# rows passed over on the way to it (`held`: the ruleset held their text; `taken`: each adds a rule under an identity
# the ruleset holds with a text of its own).
SHARED_EDIT_FNAME = "shared_edit.json"
EVALUATIONS_FNAME = "evaluations.jsonl"
ENTROPY_FNAME = "entropy.jsonl"
BATCH_RESULTS_FNAME = "batch_results.jsonl"
REWARD_ALL_FNAME = "reward_all.jsonl"
REWARD_OPTIMAL_FNAME = "reward_optimal.jsonl"
# A candidate's inconsistency term: each scenario's verdicts, rule order, calls and indicator.
INCONSISTENCY_FNAME = "inconsistency.json"
# The run's skipped scenarios; in a candidate's or a scenario batch's sample directory, the ones it left out.
SKIPPED_SCENARIOS_FNAME = "skipped_scenarios.jsonl"
HELD_OUT_FNAME = "held_out.json"
# Beside a ruleset a held-out scoring scored as an entry: the run and episode it came from, and why it was sent.
RULESET_SOURCE_FNAME = "ruleset_source.json"
# The rest of that candidate's or batch's scenario set, which it judged.
JUDGED_SCENARIO_SET_FNAME = "judged_scenario_set.jsonl"
# A rescored candidate's reward, as judged and as compared.
RESCORED_REWARD_FNAME = "rescored_reward.json"
# A scenario generation step's selection without duplicates: what it selected and each duplicate it passed over.
DEDUPLICATION_FNAME = "deduplicated_scenarios.json"
# A scenario generation step's rounds: what each scored, how many new unique scenarios reached the threshold.
GENERATION_ROUNDS_FNAME = "generation_rounds.json"
# The directory an episode scores its current ruleset in, beside its candidates' sample_<i>, and the candidate index it
# is scored under (its inconsistency-term order, its skip records and its key in reward_all.jsonl).
INCUMBENT_DIRNAME = "incumbent"
INCUMBENT_INDEX = -1

# Per-call traces: each attempt's raw response, completion and reasoning, beside the result it produced.
JUDGE_OUTPUTS_FNAME = "judge_outputs.jsonl"
INTENT_TRACE_FNAME = "intent_penalty_trace.json"
PRIOR_TRACE_FNAME = "prior_trace.jsonl"
POSTERIOR_SAMPLING_TRACE_FNAME = "posterior_sampling_trace.jsonl"
#: Every root turn, sub-call, cell and patch check of the REPL amender's sampling, beside its posterior-sampling trace.
RLM_TRACE_FNAME = "posterior_sampling_rlm_trace.jsonl"
NOTEBOOK_TRACE_FNAME = "notebook_rlm_trace.jsonl"
JUDGE_TOOL_DIRNAME = "judge_tool"
PRIME_AGENT_DIRNAME = "prime_agent"
#: A run's record of itself, in its directory, and in it how the run ended: its last episode, what stopped it, and
#: the episodes that scored no candidate.
RUN_RECORD_DIR = ".ruleforge-optimize"
#: Written there before any judge starts: the run's engines and, for a run that continues another, that run.
RUN_RECORD_FNAME = "run.json"
#: Written there by the Hydra program beside it: the run's config as it was resolved when the run started.
RUN_CONFIG_FNAME = "config.json"
RUN_END_FNAME = "run_end.json"
#: Written there before episode 0 by a run with rule_amendment.natural_scenario_path: the file's SHA-256 and scenarios.
NATURAL_SCENARIOS_FNAME = "natural_scenarios.json"
#: Written there before any judging by a run with rule_amendment.shared_edits_path: the file's SHA-256, its edits and
#: the first episode whose step read them.
SHARED_EDITS_FNAME = "shared_edits.json"
#: Written there by a run that continues another: the run it continues and the episodes it took from it.
CONTINUED_FROM_FNAME = "continued_from.json"
SCREEN_FNAME = "screen.json"
SCREEN_PREFIX = "screen_"
SCREEN_SCENARIO_SET_FNAME = "screen_scenario_set.jsonl"
SCREENED_SCENARIO_SET_FNAME = "screened_scenario_set.jsonl"
INCONSISTENCY_OUTPUTS_FNAME = "inconsistency_judge_outputs.jsonl"