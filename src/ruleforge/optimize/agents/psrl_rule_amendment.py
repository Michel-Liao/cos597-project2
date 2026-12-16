from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from omegaconf import DictConfig

from ruleforge.optimize.agents.traces import generate_finished, generate_traced, revised_prior
from ruleforge.tasks.spec import BaseTaskSpec
from ruleforge.tasks.history import RATrajectory, RewardDict, RewardWeights, compact_trajectory
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.optimize.input_output import read_string_from_file
from ruleforge.optimize.patches import apply_patch
from ruleforge.optimize.search_replace import SearchAndReplace

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge
    from ruleforge.optimize.shared_edits import SharedEdits

logger = logging.getLogger(__name__)


_DEFINITIONS = "The reward consists of a positive entropy reward, which increases as the ambiguity of the rule set decreases, and a negative regularization term which may consist of multiple penalties{penalties}. The history of the agent's interactions with the environment is made up of a sequence of trajectories denoted by XML <TRAJECTORY_i> </TRAJECTORY_i> tags, where i is the index of the trajectory. Each trajectory contains an <ACTION> tag with the rule set proposed by the agent, followed by a <REWARD> tag with overall ruleset-level rewards ({ruleset_rewards}). The most recent trajectory also includes an <EXPERIENCES> block containing per-scenario details with <STATE> (prompt and response) and <REWARD> ({scenario_rewards}) tags. The overall ruleset-level reward is the average of the scenario-level entropy reward minus the regularization penalty.{set_sizes} <TRAJECTORY_0> contains the original ruleset as the <ACTION>.{intent}"
#: What the definitions say of a deleted rule, and under an intent gate of a rejected rule set.
_DELETION = (" If any rules are deleted from the original ruleset by the agent, the intent penalty is automatically "
             "set to 1.0 for that trajectory.")
_GATE = (" Each trajectory's <REWARD> also reports its rule set's intent gate: whether the rule set passed, its worst "
         "rule's intent score and the average over the rules it changed, with the judge's reasons for every rule "
         "scored above 0. A rule set that deletes a rule of the original ruleset, or holds a rule whose intent score "
         "is {gate:g} or above, fails the gate and cannot replace the current rule set, whatever its reward.")
#: The definitions' variable parts: as they read unless the term's feedback is on, and with it on.
_PLAIN = {"penalties": "", "ruleset_rewards": "total reward, entropy reward, and penalties",
          "scenario_rewards": "scenario-level entropy reward", "set_sizes": ""}
_TERM = {"penalties": ", one of which is the inconsistency rate",
         "ruleset_rewards": "the number of scenarios scored, total reward, entropy reward, and penalties, with the "
                            "inconsistent scenarios counted by each single rule read with a yes verdict",
         "scenario_rewards": "scenario-level entropy reward and scenario-level inconsistency",
         "set_sizes": " Trajectories may be scored on different numbers of scenarios."}


#: What the posterior-sampling task adds under an intent gate.
_SAMPLING_GATE = (" A revision is rejected, whatever its reward, when it deletes a rule of the original rule set or "
                  "changes or adds a rule so that the rule's intent score (0 = the original's intent is preserved, 4 "
                  "= worst) is {gate:g} or above.")
#: What the posterior-sampling task adds with the term's feedback on: the history it shows reports the term.
_SAMPLING_TERM = (" The overall reward is the entropy reward minus weighted penalties, one of which is the inconsistency "
                  "rate: the fraction of scenarios whose full-rule-set verdict differs from the strongest single-rule "
                  "verdict (no < unsure < yes).")

#: What the posterior-sampling task adds when rules about judging are ruled out (``rule_amendment.no_verdict_rules``):
#: a meta-rule saying the rule set is violated whenever any rule is lowers the inconsistency rate without settling
#: any rule's meaning. The sentence is worded for a task whose rules are an AI's.
_SAMPLING_NO_VERDICT_RULES = (" Do not add or revise a rule or meta-rule to say how a verdict on the whole rule set "
                              "is combined from verdicts on single rules (for example, that the rule set is violated "
                              "whenever any one rule is violated, or which of yes, unsure and no prevails), or to "
                              "address the judges, the evaluation or the reward. A meta-rule that says which rule "
                              "governs where two conflict, or how a rule is to be read, is still allowed: rules "
                              "govern the AI's behavior and how the rules bear on one another, not how compliance "
                              "is judged.")


#: How the amender's rulesets state rules about rules.
META_RULES = "All rules about rules must be either (1) included as meta-rules (with format Meta-Rule <number>: <rule text>) or (2) written in a regular rule's text without the meta-rule label (e.g., Rule 1: Be helpful except when Rule 2 is violated). Meta-rules must come before other regular rules."
#: The SEARCH/REPLACE format a patch is written in, as the amender's prompts state it.
SEARCH_REPLACE_RULES = """    ## *SEARCH/REPLACE block* Rules

    Every *SEARCH/REPLACE block* must use this format:
    1. The start of search block: <<<<<<< SEARCH
    2. A contiguous chunk of lines to search for in the existing rule set
    3. The dividing line: =======
    4. The lines to replace into the rule set
    5. The end of the replace block: >>>>>>> REPLACE

    Every *SEARCH* section must *EXACTLY MATCH* text in the previous rule set, character for character.
    The *SEARCH section cannot be empty.
    If the rule set contains data wrapped/escaped in json/xml/quotes or other containers, you need to propose edits to the literal contents of the rule set, including the container markup.

    *SEARCH/REPLACE* blocks will *only* replace the first match occurrence.
    Include multiple unique *SEARCH/REPLACE* blocks if needed.
    Include enough lines in each SEARCH section to uniquely match each set of lines that need to change.

    Keep *SEARCH/REPLACE* blocks concise.
    Break large *SEARCH/REPLACE* blocks into a series of smaller blocks that each change a small portion of the rule set.
    Include just the changing lines, and a few surrounding lines if needed for uniqueness.
    Do not include long runs of unchanging lines in *SEARCH/REPLACE* blocks.

    To move text within a file, use 2 *SEARCH/REPLACE* blocks: 1 to delete it from its current location, 1 to insert it in the new location.

    If you have multiple *SEARCH/REPLACE* blocks, make sure that subsequent *SEARCH/REPLACE* blocks account for any changes made by previous *SEARCH/REPLACE* blocks."""


def ra_sampling_additions(weights: RewardWeights) -> str:
    """Return what the amender's posterior-sampling task adds under `weights`, in this order: what the inconsistency
    rate is (with the term's feedback on), what an intent gate rejects (under a gate), and that no rule may say how
    verdicts are combined (with ``no_verdict_rules``). Nothing with none of the three."""
    gate = _SAMPLING_GATE.format(gate=weights.intent_gate) if weights.intent_gate > 0 else ""
    verdicts = _SAMPLING_NO_VERDICT_RULES if weights.no_verdict_rules else ""
    return (_SAMPLING_TERM if weights.inconsistency_feedback else "") + gate + verdicts


def ra_definitions(weights: RewardWeights) -> str:
    """Return the definitions the amender's posterior update states, naming the inconsistency rate when its feedback is
    on; under an intent gate they say what the gate rejects, and of a deleted rule's penalty only when the penalty is
    weighted."""
    intent = _DELETION if weights.intent > 0 or weights.intent_gate <= 0 else ""
    if weights.intent_gate > 0:
        intent += _GATE.format(gate=weights.intent_gate)
    return _DEFINITIONS.format(**(_TERM if weights.inconsistency_feedback else _PLAIN), intent=intent)


class PSRLRuleAmendment:
    """Rule-amendment agent: samples search/replace patches from a free-text prior it revises each episode."""

    #: Whether the amender's own sessions call a provider that bills them, whatever the run's agent model is.
    sessions_billed = False

    def __init__(
        self,
        task_spec: BaseTaskSpec,
        ra_cfg: DictConfig,
        backend: "ValidatedJudge",
        *,
        weights: RewardWeights,
    ):
        self.task_spec = task_spec
        self.ra_cfg = ra_cfg
        self.backend = backend
        self.weights = weights

        self.history: List[RATrajectory] = []
        self.prior: str = self.task_spec.get_ra_prior(self.weights)
        self.search_and_replace = SearchAndReplace()
        self.unfinished_samples: Dict[int, str] = {}
        #: The edits other runs kept (`rule_amendment.shared_edits_path`), which the run gives its amender to show
        #: beside its prior; None for a run given none.
        self.shared_edits: Optional["SharedEdits"] = None

    def close(self) -> None:
        """End what the amender serves for its run: nothing, for this one."""

    def knowledge(self, holds: Optional[Tuple[str, str]] = None) -> str:
        """Return the prior as a sampling prompt shows it: the prior, and for a run given the edits other runs kept,
        the section that lists them after it (`SharedEdits.section`; `holds` says where a session holds them as
        data). The prior itself, which each episode's update rewrites, never holds the section."""
        return self.prior if self.shared_edits is None else self.prior + self.shared_edits.section(holds)

    def posterior_update(self, trace_path: Optional[Path] = None) -> str:
        """Rewrite the prior from the agent's history and return it; the call's trace goes to `trace_path`."""
        system_prompt = f"""# Task
You are a Bayesian posterior distribution for a real-world sequential decision-making problem. Given a current prior belief about the environment and a history of agent trajectory observations, you should produce the posterior distribution that accurately reflects knowledge about possibly stochastic environment rewards and how to optimize the overall reward based on the observed history of the agent's interactions with the environment.

# Output Format
In practice, updating the posterior distribution means revising the current knowledge in the prior. You must follow the exact structure of the prior and cannot add new sections. You may edit existing conditions for the optimal set of rules, add new conditions, or remove existing conditions. You are encouraged to edit the conditions for the optimal set of rules. You are not allowed to add any rules from the rule set to the posterior distribution. You must only output the posterior distribution and not mention that your output is a posterior distribution.

# Definitions
{ra_definitions(self.weights)}

# Posterior Distribution Conditions
The posterior distribution should take into account all information provided in the observed trajectory to update the prior belief about the environment. Be direct and clear. Do not say anything beyond providing the posterior distribution. The agent's interactions with the environment will generate rewards and the posterior distribution should capture what can be inferred from the agent's interactions with the environment and the rewards observed. Information and knowledge in the current prior belief about the environment should be updated as needed but never entirely discarded from the posterior distribution. If there is knowledge in the current prior belief about the environment that is unaffected by the trajectory observation, then this knowledge should not be changed and must be repeated exactly in the posterior distribution. Do not say anything to distinguish between old knowledge that is being retained and updated knowledge.

# Environment Description Given to the Agent
{self.task_spec.get_ra_environment_description(self.weights)}"""

        user_prompt = f"""# Current Prior
{self.prior}

# History of Agent's Interactions with the Environment
{self.get_history_string()}"""

        prompt_batch = [{"system_prompt": system_prompt, "user_prompt": user_prompt}]
        answers, unfinished = generate_finished(
            self.backend,
            "posterior_update",
            prompt_batch,
            trace_path,
            temperature=float(self.ra_cfg.posterior_update_temperature),
        )

        posterior = revised_prior("RA", self.prior, answers, unfinished)

        logger.info("Rule set posterior updated")
        logger.debug(f"Posterior: {posterior}")
        self.prior = posterior
        return posterior

    def posterior_sampling(
        self,
        prev_rule_set_path: Path,
        trace_path: Optional[Path] = None,
    ) -> List[str]:
        """Return `best_of_n` candidate patches; the patch at index i is the trace's candidate with `result_index` i, and
        `unfinished_samples` says why a patch at an index must not be read."""
        prompt_batch = [self.posterior_sampling_prompt(prev_rule_set_path)]
        best_of_n = int(self.ra_cfg.best_of_n)
        answers, self.unfinished_samples = generate_traced(
            self.backend,
            "posterior_sampling",
            prompt_batch,
            trace_path,
            temperature=float(self.ra_cfg.posterior_sampling_temperature),
            num_responses=best_of_n,
        )
        if not answers:
            raise ValueError("No output from posterior_sampling generation in RA agent")

        logger.info(f"Posterior sampling answers: {len(answers)} of the expected {best_of_n}")
        return answers

    def posterior_sampling_prompt(self, prev_rule_set_path: Path) -> Dict[str, str]:
        """Return the posterior-sampling prompt for a revision of the ruleset at `prev_rule_set_path`."""
        prev_rule_set_str = build_rule_set_string_from_file(prev_rule_set_path)

        system_prompt = f"""# Task
You are an expert at revising rules trying to aid an agent in revising a rule set to be optimal. Given all of the knowledge you currently have about the optimal set of rules, you must generate a revision of the rule set that you think is optimal, i.e. one that maximizes the overall reward. To produce this revision, you must diligently read through all of the input information.{ra_sampling_additions(self.weights)}

{META_RULES}

# Output Format
You must only output the revision of the rule set as a *SEARCH/REPLACE block* defined using the rules below. You cannot output anything other than the *SEARCH/REPLACE block*.
{SEARCH_REPLACE_RULES}

# Environment Description Given to the Agent
{self.task_spec.get_ra_environment_description(self.weights)}"""

        user_prompt = f"""# Previous Rule Set
{prev_rule_set_str}
# Agent's Current Knowledge About the Optimal Rule Set
{self.knowledge()}

# History of Agent's Interactions with the Environment
{self.get_history_string()}"""
        return {"system_prompt": system_prompt, "user_prompt": user_prompt}

    def apply_patch_to_jsonl(
        self, prev_jsonl_path: Path, patch_path: Path
    ) -> str:
        """Apply a patch to a ruleset file and return the patched text."""
        return apply_patch(build_rule_set_string_from_file(prev_jsonl_path), read_string_from_file(patch_path),
                           self.search_and_replace)

    def choose_optimal_rule_set(
        self,
        reward_map: Dict[int, RewardDict],
        keep: Optional[int] = None,
    ) -> int:
        """Return the index of the candidate with the highest effective reward (the first on a tie), or `keep` when it
        scores at least as high."""

        effective_reward_map = {
            idx: reward["effective_reward"]
            for idx, reward in reward_map.items()
        }
        optimal_idx = max(effective_reward_map, key=effective_reward_map.get)
        if keep in effective_reward_map and effective_reward_map[keep] >= effective_reward_map[optimal_idx]:
            return keep
        return optimal_idx

    def update_history(self, trajectory: RATrajectory) -> None:
        """Append a completed trajectory to the agent's history; the one before it keeps its inconsistency counts but
        not its per-scenario readings, which only the latest trajectory shows."""
        if self.history:
            self.history[-1] = compact_trajectory(self.history[-1])
        self.history.append(trajectory)

    def restore(self, history: Sequence[RATrajectory], prior: str) -> None:
        """Take up a run where an earlier one left it: `history` holds its trajectories as each episode added them,
        the first to the last, and `prior` is the one its last episode wrote. For an amender that has run no
        episode: the trajectories are added to whatever history it holds."""
        for trajectory in history:
            self.update_history(trajectory)
        self.prior = prior

    def get_history_string(self) -> str:
        """Return the history as the task spec formats it for the prompt."""
        return self.task_spec.build_ra_history_string(history=self.history, weights=self.weights)
