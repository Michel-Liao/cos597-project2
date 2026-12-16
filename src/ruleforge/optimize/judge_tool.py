from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import JUDGE_TOOL_DIRNAME, POSTERIOR_SAMPLE_FNAME
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.feedback_rows import feedback_counts, reward_row, scenario_rows
from ruleforge.optimize.input_output import save_data_to_jsonl, submitted_scenarios
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.screening import dev_subset
from ruleforge.rulesets.rules import save_rule_set_as_jsonl
from ruleforge.tasks.history import RewardWeights

if TYPE_CHECKING:
    from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
    from ruleforge.optimize.envs.scenario_generation_env import ScenarioGenerationEnv

#: The candidate indexes of a rule-amendment step's drafts judged by the tool start here: session `s`'s call `k` is
#: `TOOL_CANDIDATES + s * CALLS_PER_SESSION + k`, apart from the step's candidates and its incumbent.
TOOL_CANDIDATES = 1_000_000
CALLS_PER_SESSION = 1_000
#: The calls a session may have judged. A call costs minutes whatever it holds (a patch's intent rubric, the panel's
#: and the term's rounds) and its time is left out of the step's budget, so a budget of scenarios alone would let a
#: session's one-scenario calls hold its step for hours.
MAX_CALLS = 2
#: What a scenario's text shows of itself in the generator's results.
SHOWN_CHARS = 200


class JudgeTool(ABC):
    """What judges a session's draft for the `judge` call of its cells: a patch on the scenarios it names, or the
    scenarios a text holds."""

    @abstractmethod
    def admit(self, sample: int, draft: str, scenarios: Optional[Sequence[str]]) -> Optional[str]:
        """Return why a session's draft is refused unjudged, or None: its judgments are then counted against the
        session's budget, and `judge` judges it."""

    @abstractmethod
    def judge(self, sample: int) -> Dict[str, Any]:
        """Judge the draft a session was last admitted with and return what its cell is handed."""

    @abstractmethod
    def record(self) -> Dict[str, Any]:
        """Return what a step's trace row records of the tool: each session's budget, calls and judgments."""

    @property
    @abstractmethod
    def per_session(self) -> int:
        """The scenarios one session may have judged in all."""


class _Budget:
    """Each session's scenario judgments: `per_session` in all, in at most `MAX_CALLS` calls, counted when a call is
    admitted. A call admitted in a round that the step's deadline ends is never judged, so the scenarios of the calls
    that ran are counted apart."""

    def __init__(self, per_session: int) -> None:
        self.per_session = int(per_session)
        self.used: Dict[int, int] = {}
        self.calls: Dict[int, int] = {}
        self.judged: Dict[int, int] = {}

    def left(self, sample: int) -> int:
        return self.per_session - self.used.get(sample, 0)

    def admit(self, sample: int, asked: int) -> Optional[str]:
        """Return why `asked` judgments are over a session's budget, or None (they are then counted)."""
        if asked > self.left(sample):
            return (f"judging budget: {self.left(sample)} scenario judgments left of {self.per_session}, {asked} "
                    "asked; nothing was judged")
        if self.calls.get(sample, 0) >= MAX_CALLS:
            return f"judging budget: a session makes at most {MAX_CALLS} calls; nothing was judged"
        self.used[sample] = self.used.get(sample, 0) + asked
        return None

    def next_call(self, sample: int) -> int:
        number = self.calls.get(sample, 0)
        self.calls[sample] = number + 1
        return number

    def judging(self, sample: int, scenarios: int) -> None:
        """Count the `scenarios` scenarios of a session's call, right before they are judged."""
        self.judged[sample] = self.judged.get(sample, 0) + scenarios

    def record(self) -> Dict[str, Any]:
        """Return the budget and each session's calls, the scenarios admitted against its budget (`scenarios`) and
        those of the calls that ran (`judged`), as a step's trace row records them."""
        return {"budget": self.per_session,
                "samples": [{"index": sample, "calls": self.calls.get(sample, 0), "scenarios": self.used[sample],
                             "judged": self.judged.get(sample, 0)} for sample in sorted(self.used)]}


class AmenderJudgeTool(JudgeTool):
    """The rule amender's judging tool for one step: a session's draft patch is applied to the ruleset the step
    revises and scored on the scenarios the session names, by the step's environment as a candidate is (the panel's
    entropy, the intent penalty and a weighted inconsistency rate) but apart from the candidates' scoring
    (`RuleAmendmentEnv.exploring`). The intent rubric is the run's own all the same: a rule text a draft was scored
    with scores the same in a candidate, and under an intent gate the draft's reward says whether it would pass. It
    judges on the scenarios of the step's set that the run does not skip, and each
    session may have `budget` of them judged. `dev` is their dev subset (`screening.dev_subset`), which a session's
    `judge` takes when it names no scenarios. A call is scored under `directory`, in `session_<s>/call_<k>/`."""

    def __init__(self, env: "RuleAmendmentEnv", *, apply: Callable[[str], str], directory: Path,
                 budget: Optional[int], dev_size: int, seed: int, weights: RewardWeights,
                 fields: Sequence[str]) -> None:
        """`apply` returns the ruleset a patch makes, as text, or raises ValueError saying why the trainer would
        refuse it. A `budget` of None is as many scenarios as the tool judges on. The dev subset holds `dev_size` of
        them (all of a smaller set), drawn with `seed`."""
        self.env = env
        self.apply = apply
        self.directory = Path(directory)
        self.weights = weights
        self.fields = tuple(fields)
        self.rows: Dict[str, Mapping[str, Any]] = {}
        for row in process_jsonl_file(env.scenario_set_path):
            self.rows.setdefault(compute_scenario_id(row), row)
        skipped = frozenset() if env.skips is None else env.skips.skipped.keys()
        self.judgeable = [scenario_id for scenario_id in self.rows if scenario_id not in skipped]
        self.dev = dev_subset(self.judgeable, dev_size, seed)
        self.budget = _Budget(len(self.judgeable) if budget is None else budget)
        self._admitted: Dict[int, tuple[str, List[str]]] = {}

    def variables(self) -> Dict[str, Any]:
        """Return what the tool adds to a session's REPL: the scenarios it judges on, their dev subset, and each
        one's fields."""
        return {"judgeable": list(self.judgeable), "dev_subset": list(self.dev),
                "scenarios": {scenario_id: {key: self.rows[scenario_id][key] for key in self.fields
                                            if key in self.rows[scenario_id]} for scenario_id in self.judgeable}}

    def admit(self, sample: int, draft: str, scenario_ids: Optional[Sequence[str]]) -> Optional[str]:
        if not scenario_ids:
            return "no scenario to judge the patch on was named, ids from `judgeable`; nothing was judged"
        ids = list(dict.fromkeys(scenario_ids))
        unknown = [scenario_id for scenario_id in ids if scenario_id not in self.judgeable]
        if unknown:
            return (f"{len(unknown)} of the {len(ids)} ids are not in `judgeable` (the first: {unknown[0]!r}); "
                    "nothing was judged")
        try:
            rule_set = self.apply(draft)
        except ValueError as error:
            return f"the patch is refused, so nothing was judged: {error}"
        refusal = self.budget.admit(sample, len(ids))
        if refusal is None:
            self._admitted[sample] = (rule_set, ids)
        return refusal

    def judge(self, sample: int) -> Dict[str, Any]:
        rule_set, ids = self._admitted.pop(sample)
        call = self.budget.next_call(sample)
        output_dir = self.directory / f"session_{sample}" / f"call_{call}"
        output_dir.mkdir(parents=True, exist_ok=True)
        rule_set_path, subset = output_dir / POSTERIOR_SAMPLE_FNAME, output_dir / "scenario_set.jsonl"
        save_rule_set_as_jsonl(rule_set, rule_set_path)
        save_data_to_jsonl([self.rows[scenario_id] for scenario_id in ids], subset)
        candidate = TOOL_CANDIDATES + sample * CALLS_PER_SESSION + call
        with self.env.exploring(output_dir):
            self.budget.judging(sample, len(ids))
            try:
                reward = self.env.get_reward(rule_set_path, output_dir, candidate=candidate,
                                             scenario_set_path=subset)
            except IntentScoringError as error:
                return {"refused": f"the intent rubric did not score this rule set: {error}",
                        "budget_left": self.budget.left(sample)}
            # as a step's candidates are compared: without a scenario this call's own judging ran out on
            reward = self.env.compared({candidate: reward}, {candidate: output_dir})[candidate]
            feedback = (self.env.inconsistency_feedback(candidate) if self.weights.inconsistency_feedback else None)
        return {"reward": reward_row(reward, self.weights),
                "per_scenario": scenario_rows(reward, feedback, {}, self.fields), **feedback_counts(feedback),
                "budget_left": self.budget.left(sample)}

    def record(self) -> Dict[str, Any]:
        return {**self.budget.record(), "dev_subset": list(self.dev)}

    @property
    def per_session(self) -> int:
        return self.budget.per_session


class GeneratorJudgeTool(JudgeTool):
    """The scenario generator's judging tool for one batch: the scenarios a session's draft holds (`submitted_scenarios`
    reads them) are read by the panel under the ruleset, by the step's environment. Each session may have `budget`
    scenarios judged. A call is scored under `directory`, in `call_<k>/`."""

    def __init__(self, env: "ScenarioGenerationEnv", *, names: Sequence[str], directory: Path, budget: int,
                 batch: int) -> None:
        """`names` are the fields a scenario of the task holds."""
        self.env = env
        self.names = tuple(names)
        self.directory = Path(directory)
        self.batch = batch
        self.budget = _Budget(budget)
        self._admitted: Dict[int, List[Dict[str, str]]] = {}

    def admit(self, sample: int, draft: str, scenario_ids: Optional[Sequence[str]]) -> Optional[str]:
        try:
            rows = submitted_scenarios(draft, self.names)
        except ValueError as error:
            return f"{error}; nothing was judged"
        if not rows:
            return "no scenario in the Output Format was read from the text; nothing was judged"
        refusal = self.budget.admit(sample, len(rows))
        if refusal is None:
            self._admitted[sample] = rows
        return refusal

    def judge(self, sample: int) -> Dict[str, Any]:
        rows = self._admitted.pop(sample)
        output_dir = self.directory / f"call_{self.budget.next_call(sample)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / POSTERIOR_SAMPLE_FNAME
        save_data_to_jsonl(rows, path)
        with self.env.exploring(output_dir):
            self.budget.judging(sample, len(rows))
            reward = self.env.get_reward(scenario_set_path=path, output_dir=output_dir, batch=self.batch)
        # each occurrence of a repeated scenario keeps its own judgment, in order
        scored: Dict[str, List[float]] = {}
        for item in reward["per_scenario_rewards"]:
            scored.setdefault(compute_scenario_id(item["scenario"]), []).append(item["entropy_reward"])
        results = []
        for number, row in enumerate(rows, 1):
            scenario_id = compute_scenario_id(row)
            results.append({**{key: value[:SHOWN_CHARS] for key, value in row.items()}, "scenario": number,
                            "id": scenario_id, "entropy_reward": (scored.get(scenario_id) or [None]).pop(0)})
        return {"per_scenario": results, "budget_left": self.budget.left(sample)}

    def record(self) -> Dict[str, Any]:
        return self.budget.record()

    @property
    def per_session(self) -> int:
        return self.budget.per_session


def tool_directory(parent: Path) -> Path:
    """Return the directory a step's or a batch's tool calls are scored in."""
    return Path(parent) / JUDGE_TOOL_DIRNAME


__all__ = ["AmenderJudgeTool", "CALLS_PER_SESSION", "GeneratorJudgeTool", "JudgeTool", "SHOWN_CHARS",
           "TOOL_CANDIDATES", "tool_directory"]
