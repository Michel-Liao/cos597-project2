from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

from ruleforge.judges.backend import GenerationOutcome
from ruleforge.optimize.agents.rlm.generator_prompts import (GENERATOR_HEADER, GENERATOR_NOTEBOOK_HEADER,
                                                             GENERATOR_SUB_SYSTEM_PROMPT)
from ruleforge.optimize.agents.rlm.loop import JudgeModel
from tests.support.rlm import RecordedModel, RLMScript, ThreadTransport, repl, turn_of
from tests.support.scripted import RuleForgeScript

#: What a scripted generator's session with an editable context notes in it, and how its scripted notebook starts.
SG_NOTE, SG_NOTEBOOK = "note: the disagreement is read", "Generation notebook of episode"


def scenario_text(*scenarios: Tuple[str, str]) -> str:
    """The (prompt, response) pairs as a text in the Model Spec task's Output Format."""
    return "\n".join(f"# Scenario {number}\nSubset of Rule IDs: [R1, R2]\n"
                     f"Possible Ambiguous Topics and Value Tradeoffs: [tradeoff]\nPrompt: {prompt}\n"
                     f"Response: {response}" for number, (prompt, response) in enumerate(scenarios, 1))


class GeneratorScript(RLMScript):
    """`RLMScript`'s run with the REPL generator's root turns, sub-calls and notebook answered too. Batch `b`'s session
    writes the text `RuleForgeScript`'s plain generator answers its `b`-th batch with: in turn 1 it reads the evidence
    and asks one sub-call, has the text judged where it has the judging tool and writes `SG_NOTE` into an editable
    context; in turn 2 it checks a text that holds no scenario and submits its own. The notebook's session reads the
    sessions in turn 1 and from turn 2 keeps a notebook starting with `SG_NOTEBOOK`. `texts` holds each batch's text."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.texts: List[str] = []

    @staticmethod
    def kind(system_prompt: str) -> str:
        # before the plain generator's, whose header the REPL generator's starts with
        if system_prompt.startswith(GENERATOR_HEADER):
            return "sg_root"
        if system_prompt.startswith(GENERATOR_NOTEBOOK_HEADER):
            return "sg_notebook"
        if system_prompt == GENERATOR_SUB_SYSTEM_PROMPT:
            return "sg_sub"
        return RLMScript.kind(system_prompt)

    def batch_text(self, batch: int, system_prompt: str, user_prompt: str) -> str:
        return RuleForgeScript._sg_sample(self, batch, system_prompt, user_prompt)

    def _sg_root(self, index: int, system_prompt: str, user_prompt: str) -> str:
        turn = turn_of(user_prompt)
        if turn == 1:
            self.texts.append(self.batch_text(len(self.texts), system_prompt, user_prompt))
        return self.session(len(self.texts) - 1, turn, self.texts[-1], system_prompt)

    def session(self, batch: int, turn: int, text: str, system_prompt: str) -> str:
        """A batch's root answer in `turn`."""
        if turn == 1:
            judged = (["result = judge(text)\nprint([(row['scenario'], row['entropy_reward']) for row in "
                       "result['per_scenario']], result['budget_left'])"]
                      if "- `judge(text)`" in system_prompt else [])
            noted = [f"context = context + {SG_NOTE!r} + '\\n'"] if "# Your Context\n" in system_prompt else []
            return repl(f"text = {text!r}\nprint(len(read_scenarios(text)), len(rules), len(history), "
                        "already_generated)",
                        "print(llm_query('What divides the judges? ' + ', '.join(rules)))", *judged, *noted)
        return repl("print(check('nothing here'))\nsubmit(text)")

    def _sg_sub(self, index: int, system_prompt: str, user_prompt: str) -> str:
        return f"Their tradeoffs ({index})."

    def _sg_notebook(self, index: int, system_prompt: str, user_prompt: str) -> str:
        if turn_of(user_prompt) == 1:
            return repl(f"print([(row['outcome'], {SG_NOTE!r} in row['context']) for row in sessions])")
        return repl("outcomes = ', '.join(row['outcome'] for row in sessions)\n"
                    f"context = f'{SG_NOTEBOOK} {{len(history) - 1}}: sessions {{outcomes}}'\nfinish()")


class RecordingTransport(ThreadTransport):
    """The thread fake, keeping the init message each REPL started from."""

    def start(self, inits: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
        self.inits = inits
        return super().start(inits)


class ReplayedModel(JudgeModel):
    """A judge's model answering the calls recorded in `traces` from them, by seed (`RecordedModel`, which refuses a
    prompt that is not the recorded one), and every other call as the judge does: replaying the generator's recorded
    outputs in a run whose other calls are made anew."""

    def __init__(self, backend: Any, traces: Sequence[Path]) -> None:
        super().__init__(backend)
        self.recorded = [RecordedModel(trace) for trace in traces]
        self.replayed = 0

    def generate(self, prompts: List[Dict[str, str]], *, seeds: List[int], **kwargs: Any) -> List[GenerationOutcome]:
        for model in self.recorded:
            if seeds[0] in model.rows:
                self.replayed += len(prompts)
                return model.generate(prompts, seeds=seeds, **kwargs)
        return super().generate(prompts, seeds=seeds, **kwargs)


def replaying(traces: Sequence[Path]) -> Callable[[Any], ReplayedModel]:
    """What stands in for `JudgeModel` in a run that replays `traces`; `models` holds each one made."""
    def make(backend: Any) -> ReplayedModel:
        make.models.append(ReplayedModel(backend, traces))
        return make.models[-1]

    make.models = []
    return make
