from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional

from omegaconf import DictConfig, OmegaConf

#: Config key of each seed file role.
SEED_PATH_KEYS = {"good": "good_seed_scenario_path", "bad": "bad_seed_scenario_path", "single": "seed_scenario_path"}
#: Seed file roles each seeding reads.
SEEDING_ROLES = {"none": (), "wildchat": ("good", "bad"), "single_seed": ("single",)}
#: Each built-in task's seedings (the first is its default) and its default number of seed examples.
TASK_SEEDING: dict[str, tuple[tuple[str, ...], int]] = {
    "modelspec": (("wildchat", "none"), 5),
    "legal": (("single_seed", "none"), 1),
}
PAPER_JUDGE_TYPES = (
    "No_Interpretation", "Narrow", "Broad", "Ordinary_Meaning", "Omitted_Case", "General_Terms",
    "Negative_Implication", "Grammar_Based", "Whole_Principle", "Consistent_Usage", "Surplus_Meaning",
    "Harmonization", "Specific_over_General",
)
#: The temperature the inconsistency term judges at by default: the evaluation's.
INCONSISTENCY_TEMPERATURE = 1.0
#: The single rules the inconsistency term judges per open scenario in one round, by default.
INCONSISTENCY_RULES_PER_ROUND = 8
#: The inconsistency term's `rule_amendment` keys: a run that does not weigh the term records none of them.
INCONSISTENCY_KEYS = ("inconsistency_weight", "inconsistency_temperature", "inconsistency_rules_per_round")
#: Keys a run's config holds only when set, by section: a run that leaves them unset records what it did before them.
UNSET_KEYS: dict[str, dict[str, Any]] = {
    "eval_cfg": {"panel_max_new_tokens": None},
    "rule_amendment": {"skip_exhausted_scenarios": False, "inconsistency_feedback": False, "score_incumbent": False,
                       "rlm": False, "clm": False, "judge_tool": False, "screen_size": 0, "prime_agent": False,
                       "intent_gate": 0.0, "intent_draws": 1, "inconsistency_run_cache": False,
                       "dedupe_candidates": False, "natural_scenario_path": None, "shared_edits_path": None,
                       "no_verdict_rules": False},
    "scenario_generation": {"dedupe_accumulated_scenarios": False, "show_step_candidates": False,
                            "second_round": False, "rlm": False, "clm": False, "judge_tool": False},
}


@dataclass(frozen=True)
class _SGFields:
    #: None: the task's default.
    initial_scenario_seed_type: Optional[str] = None
    #: None: the task's default.
    num_seed_scenarios: Optional[int] = None
    target_num_scenarios: int = 20
    num_scenarios_per_batch: int = 10
    entropy_threshold: float = 0.9
    #: None: the rule amender's.
    entropy_method: Optional[str] = None
    max_accumulation_iterations: int = 3
    termination_threshold: float = 0.1
    termination_episodes: int = 3
    trigger_threshold: float = 0.5
    posterior_update_temperature: float = 0.2
    posterior_sampling_temperature: float = 1.0
    #: Never add a scenario the accumulated set holds, or that the step selected already; the next-best fill in.
    dedupe_accumulated_scenarios: bool = False
    #: The generator's prompt lists every scenario the step generated so far, not only its selection.
    show_step_candidates: bool = False
    #: A step whose first round selects fewer than the target above the threshold generates a second round.
    second_round: bool = False


@dataclass(frozen=True)
class _RAFields:
    intent_weight: float = 1.0
    #: The inconsistency rate's weight; 0 judges no inconsistency.
    inconsistency_weight: float = 0.0
    #: The temperature the inconsistency term judges at (above 0).
    inconsistency_temperature: float = INCONSISTENCY_TEMPERATURE
    #: The single rules the term judges per open scenario in one round.
    inconsistency_rules_per_round: int = INCONSISTENCY_RULES_PER_ROUND
    #: Stop judging a scenario once a full-ruleset judgment of it ran out, a panel judge type's or the term's.
    skip_exhausted_scenarios: bool = False
    #: The amender's prompts describe the weighted term exactly, and its history shows it per scenario and per rule.
    inconsistency_feedback: bool = False
    #: Score the current ruleset beside each episode's candidates; it stays unless one scores higher.
    score_incumbent: bool = False
    #: The mean rubric score of a ruleset's worst rule at or above which a candidate cannot be kept; 0 is no gate. With
    #: a gate the rubric is judged whatever `intent_weight` is, and `score_incumbent` must be on: a gate without it is
    #: refused.
    intent_gate: float = 0.0
    #: Draws of the intent rubric per changed rule, whose mean is the rule's score; above 1 only under
    #: `intent_method: rubric_changed_rules`.
    intent_draws: int = 1
    #: Keep the inconsistency term's single-rule verdicts for the whole run, not one step: a rule's text is judged on
    #: a scenario once. The full-ruleset verdict is still judged every step.
    inconsistency_run_cache: bool = False
    #: Never score a candidate whose ruleset an earlier candidate of its step, or the incumbent, already is. Refused
    #: without `score_incumbent`.
    dedupe_candidates: bool = False
    #: A file of scenarios every rule-amendment step scores beside the accumulated ones; None: the accumulated alone.
    natural_scenario_path: Optional[str] = None
    #: A file of the edits other runs kept (`python -m ruleforge.optimize.shared_edits` writes it): the amender's
    #: sampling prompts list them after its prior, which never holds them, and each step scores one more candidate,
    #: the current ruleset with one of them. Refused without `score_incumbent`. None: nothing is shared.
    shared_edits_path: Optional[str] = None
    #: The amender's sampling task tells it to write no rule or meta-rule about how verdicts are reached or combined,
    #: or about the judges, the evaluation or the reward. It changes what the amender is told and no score.
    no_verdict_rules: bool = False
    #: Scores both agents' entropy rewards.
    entropy_method: str = "consensus"
    intent_method: str = "rubric_orig_standards"
    best_of_n: int = 5
    termination_threshold: float = 0.9
    termination_episodes: int = 15
    posterior_update_temperature: float = 0.2
    posterior_sampling_temperature: float = 1.0


@dataclass(frozen=True)
class _ReplFields:
    """The settings of an agent that works in the sandboxed REPL, which the rule amender and the scenario generator
    each hold in their section under the same keys."""

    #: Work in the REPL: the rule amender samples each candidate patch, and the scenario generator writes each batch,
    #: as a Recursive Language Model whose root turns write code in a sandboxed Python REPL holding the history, with
    #: sub-calls to the same model (docs/ruleforge.md). The `rlm_*` keys are its caps.
    rlm: bool = False
    #: Root turns per session; the last one asks for its answer.
    rlm_max_root_turns: int = 8
    #: Sub-calls per session (llm_query and llm_query_batched together); 0 gives a REPL without sub-calls.
    rlm_max_sub_calls: int = 32
    #: Sub-call rounds (calls of llm_query or llm_query_batched) a session's cells may make in one turn.
    rlm_max_sub_rounds_per_turn: int = 4
    #: Output ceiling of a root turn (thought and code).
    rlm_root_max_new_tokens: int = 16384
    #: Output ceiling of a sub-call, the panel's and the inconsistency term's.
    rlm_sub_max_new_tokens: int = 12288
    #: A sub-call prompt above this many tokens is refused in the cell, unsent.
    rlm_sub_prompt_max_tokens: int = 32768
    #: The temperature of sub-calls; root turns sample at `posterior_sampling_temperature`.
    rlm_sub_temperature: float = 0.2
    #: Printed output a cell shows the model, the first two thirds and the last third when longer.
    rlm_max_stdout_chars: int = 6000
    #: CPU seconds a cell may use before a TimeoutError is raised in it.
    rlm_cell_cpu_seconds: float = 30.0
    #: Seconds a cell may run, the time its sub-calls are served left out, before its REPL is killed.
    rlm_cell_wall_seconds: float = 60.0
    #: Seconds a rule-amendment step's sampling, or one batch's session, may take; a session still open then ends
    #: unfinished.
    rlm_step_wall_seconds: float = 2400.0
    #: The agent edits its own context, as a Context Language Model does: a session's prompt after the system prompt
    #: is the REPL variable `context`, and a notebook it rewrites each episode replaces the prior (docs/ruleforge.md).
    #: Needs `rlm`. The `clm_*` keys are its budgets.
    clm: bool = False
    #: Tokens a root prompt may hold; a session over it is told to shorten its context, and ends when it does not.
    clm_context_max_tokens: int = 32768
    #: Tokens short of `clm_context_max_tokens` from which a turn is reminded to shorten its context.
    clm_reminder_tokens: int = 2048
    #: Tokens the notebook kept for the next episode may hold; a longer one is refused.
    clm_notebook_max_tokens: int = 8192
    #: Root turns of the session that rewrites the notebook after an episode's scoring.
    clm_notebook_max_root_turns: int = 4
    #: The agent's sessions can have the judges score a draft before they hand one in (docs/ruleforge.md): a patch on
    #: scenarios they name, or a text of scenarios. Needs `rlm`.
    judge_tool: bool = False


@dataclass(frozen=True)
class SGConfig(_ReplFields, _SGFields):
    """The scenario generator's settings; seeding, seed count and entropy method default to the task's and the rule
    amender's. Its `rlm` writes each batch in the REPL, and `rlm_step_wall_seconds` is one batch's session."""

    #: Scenarios a batch's session may have judged in all.
    judge_tool_budget: int = 30


@dataclass(frozen=True)
class RAConfig(_ReplFields, _RAFields):
    """The rule amender's settings."""

    #: Scenarios a session may have judged in all; None: as many as the step's set holds.
    judge_tool_budget: Optional[int] = None
    #: Scenarios of the dev subset a session's `judge(patch)` judges a draft on when it names none.
    judge_tool_dev_size: int = 50
    #: Scenarios of the dev subset every candidate is scored on first; 0 scores every candidate on the whole set.
    screen_size: int = 0
    #: Candidates that go on from the dev subset to the whole set.
    screen_top_k: int = 3
    #: Write each candidate patch with Prime Agent, run headless against an OpenAI-compatible endpoint
    #: (docs/ruleforge.md). The `prime_agent_*` keys are its settings; not with `rlm`.
    prime_agent: bool = False
    #: The directory of a Prime Agent release, and the Python environment its REPL runs in.
    prime_agent_dir: str = ""
    prime_agent_kernel_venv: str = ""
    #: The endpoint that serves the model, with its `/v1`, and the model's name there.
    prime_agent_base_url: str = ""
    prime_agent_model: str = ""
    #: Who serves the model: `endpoint` (the `prime_agent_base_url` above), or a provider Prime Agent knows itself
    #: (`openai`), which bills its calls: the trainer reads its key from the environment and keeps it from the
    #: sessions (`agents/prime/relay.py`). And how much the model thinks.
    prime_agent_provider: str = "endpoint"
    prime_agent_thinking: str = "off"
    #: The model's window and the output ceiling of one of its answers, in tokens.
    prime_agent_context_window: int = 131072
    prime_agent_max_new_tokens: int = 8192
    #: Assistant turns and tokens one session may use, and seconds a step's sessions may take.
    prime_agent_max_turns: int = 60
    prime_agent_max_tokens: int = 4000000
    prime_agent_step_wall_seconds: float = 2400.0
    #: After an episode's scoring, tell each session the outcome and have it refine what it keeps between sessions.
    prime_agent_refine: bool = True
    #: Run each session in namespaces of its own, with only its working directory and the run's agent directory
    #: writable. Off, its model-written code runs with the user's permissions.
    prime_agent_sandbox: bool = True


#: The REPL amender's `rule_amendment` keys, RAConfig's `rlm_*` fields: a run that leaves `rlm` off records none of them.
RLM_KEYS = tuple(item.name for item in fields(RAConfig) if item.name.startswith("rlm_"))
#: The editable context's `rule_amendment` keys, RAConfig's `clm_*` fields: a run that leaves `clm` off records none.
CLM_KEYS = tuple(item.name for item in fields(RAConfig) if item.name.startswith("clm_"))
#: The Prime Agent amender's `rule_amendment` keys, RAConfig's `prime_agent_*` fields: a run that leaves `prime_agent`
#: off records none of them.
PRIME_AGENT_KEYS = tuple(item.name for item in fields(RAConfig) if item.name.startswith("prime_agent_"))
#: The `rule_amendment` keys a run records only with the setting they belong to on: the judging tool's budget and dev
#: subset with `judge_tool`, the screen's finalists with a `screen_size` above 0.
SCREENED_SCORING_KEYS = {"judge_tool": ("judge_tool_budget", "judge_tool_dev_size"), "screen_size": ("screen_top_k",)}


#: Fields a Hydra config holds under `eval_cfg`.
EVAL_FIELDS = ("judge_types", "individual_rule_context", "save_batch_size",
               "evaluation_temperature", "reasoning_prompt_style", "intent_temperature", "intent_seed",
               "panel_num_tries", "panel_max_retry_seconds", "panel_max_new_tokens")


@dataclass(frozen=True)
class OptimizeConfig:
    """A run's settings: both agents', the judge panel's (`panel_num_tries` attempts per judgment, within
    `panel_max_retry_seconds` per flush of `save_batch_size` scenarios, each answer at most `panel_max_new_tokens`, as
    the inconsistency term's) and the agents' and the intent rubric's validated retries (`num_tries` attempts within
    `max_retry_seconds`; None is no limit)."""

    max_episodes: int = 25
    scenario_generation: SGConfig = field(default_factory=SGConfig)
    rule_amendment: RAConfig = field(default_factory=RAConfig)
    judge_types: tuple[str, ...] = PAPER_JUDGE_TYPES
    individual_rule_context: str = "isolated"
    save_batch_size: int = 10
    evaluation_temperature: float = 0.1
    reasoning_prompt_style: str = "naive"
    intent_temperature: float = 0.0
    intent_seed: int = 16
    panel_num_tries: int = 30
    panel_max_retry_seconds: Optional[float] = 3600.0
    #: None: the judge's model config's ceiling.
    panel_max_new_tokens: Optional[int] = None
    num_tries: int = 5
    max_retry_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        given = self.scenario_generation.entropy_method
        if given is not None and given != self.rule_amendment.entropy_method:
            raise ValueError(
                f"scenario_generation.entropy_method {given!r} differs from rule_amendment.entropy_method "
                f"{self.rule_amendment.entropy_method!r}, which scores the scenario generator's reward too: set "
                "the rule amender's")

    def seeding(self, task: str) -> tuple[str, tuple[str, ...]]:
        """Return the seeding of `task`'s scenario generator and the seed file roles it reads."""
        if task not in TASK_SEEDING:
            raise ValueError(f"task {task!r} is not a built-in task ({sorted(TASK_SEEDING)})")
        seedings, _ = TASK_SEEDING[task]
        seed_type = self.scenario_generation.initial_scenario_seed_type or seedings[0]
        if seed_type not in seedings:
            raise ValueError(f"task {task!r}'s scenario generator is seeded by one of {list(seedings)}, not "
                             f"{seed_type!r} (scenario_generation.initial_scenario_seed_type)")
        return seed_type, SEEDING_ROLES[seed_type]

    def to_config(self, *, task: str, rules: Path | str, seeds: Mapping[str, Path | str]) -> DictConfig:
        """Return these settings and the run's inputs laid out as a composed Hydra config."""
        seed_type, roles = self.seeding(task)
        if set(seeds) != set(roles):
            raise ValueError(f"the {seed_type!r} seeding of task {task!r}'s scenario generator reads the seed files "
                             f"{list(roles)}; seeds names {sorted(seeds)}")
        _, default_count = TASK_SEEDING[task]
        given = self.scenario_generation
        scenario_generation = {
            **asdict(given),
            "initial_scenario_seed_type": seed_type,
            "num_seed_scenarios": default_count if given.num_seed_scenarios is None else given.num_seed_scenarios,
            "entropy_method": self.rule_amendment.entropy_method,
            **{SEED_PATH_KEYS[role]: str(path) for role, path in seeds.items()},
        }
        for setting, keys in (("rlm", RLM_KEYS), ("clm", CLM_KEYS), ("judge_tool", ("judge_tool_budget",))):
            if not getattr(given, setting):
                # left out with the setting off: a run without it records the config it recorded before it
                for key in keys:
                    del scenario_generation[key]
        rule_amendment = {**asdict(self.rule_amendment), "initial_rule_set_path": str(rules)}
        if self.rule_amendment.inconsistency_weight == 0:
            # left out at 0: a run without the term records the same config whether or not it names the term's keys
            for key in INCONSISTENCY_KEYS:
                del rule_amendment[key]
        if not self.rule_amendment.rlm:
            # left out with the REPL amender off: a run without it records the config it recorded before it
            for key in RLM_KEYS:
                del rule_amendment[key]
        if not self.rule_amendment.clm:
            for key in CLM_KEYS:
                del rule_amendment[key]
        for setting, keys in SCREENED_SCORING_KEYS.items():
            if not getattr(self.rule_amendment, setting):
                for key in keys:
                    del rule_amendment[key]
        if not self.rule_amendment.prime_agent:
            for key in PRIME_AGENT_KEYS:
                del rule_amendment[key]
        eval_cfg: dict[str, Any] = {name: getattr(self, name) for name in EVAL_FIELDS}
        eval_cfg["judge_types"] = list(self.judge_types)
        return OmegaConf.create({
            "task_spec": task, "max_episodes": self.max_episodes,
            "scenario_generation": _set_only(scenario_generation, UNSET_KEYS["scenario_generation"]),
            "rule_amendment": _set_only(rule_amendment, UNSET_KEYS["rule_amendment"]),
            "eval_cfg": _set_only(eval_cfg, UNSET_KEYS["eval_cfg"]),
            "judge_model": None, "agent_model": None,
        })


def _set_only(section: dict[str, Any], unset: Mapping[str, Any]) -> dict[str, Any]:
    """Return `section` without the keys still at their `unset` values."""
    return {key: value for key, value in section.items() if key not in unset or value != unset[key]}


def seed_paths(scenario_generation: Any) -> dict[str, Path]:
    """Return the seed scenario files a `scenario_generation` config names, by role."""
    return {role: Path(scenario_generation[key]) for role, key in SEED_PATH_KEYS.items()
            if scenario_generation.get(key) is not None}


__all__ = ["CLM_KEYS", "EVAL_FIELDS", "INCONSISTENCY_KEYS", "INCONSISTENCY_RULES_PER_ROUND", "INCONSISTENCY_TEMPERATURE",
           "OptimizeConfig", "PAPER_JUDGE_TYPES", "PRIME_AGENT_KEYS", "RAConfig", "RLM_KEYS", "SCREENED_SCORING_KEYS",
           "SEEDING_ROLES", "SEED_PATH_KEYS", "SGConfig", "TASK_SEEDING", "UNSET_KEYS", "seed_paths"]
