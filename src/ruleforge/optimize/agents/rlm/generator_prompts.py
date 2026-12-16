from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from ruleforge.optimize.agents.rlm.prompts import (NOTEBOOK_LAST_TURN, SessionKind, context_section, repl_rules,
                                                   sub_calls)
from ruleforge.optimize.agents.rlm.worker import GENERATOR, GENERATOR_NOTEBOOK
from ruleforge.optimize.judge_tool import MAX_CALLS

if TYPE_CHECKING:
    from ruleforge.optimize.agents.rlm.settings import CLMSettings, RLMSettings

#: How a root prompt's system prompt starts; nothing else the generator sends starts so.
GENERATOR_HEADER = "# Task\nYou are an expert at creating scenarios working in a Python REPL"
#: How the system prompt of the generator's notebook's session starts.
GENERATOR_NOTEBOOK_HEADER = ("# Task\nYou keep the notebook of an expert at creating scenarios working in a Python "
                             "REPL")
#: The system prompt of every sub-call of the generator's sessions.
GENERATOR_SUB_SYSTEM_PROMPT = (
    "# Task\nYou answer one question a scenario generator working in a Python REPL asks you about rules, about "
    "scenarios (a user's prompt and an assistant's response) or about how judges of the rules read them. Answer from "
    "the text you are given only. Be concise.")
#: What a generator's session is told its sub-calls are for.
_GENERATOR_SUB_CALLS = ("Use sub-calls to analyse the evidence you were given or to draft and vary scenarios, such as "
                        "what the scenarios the judges disagreed on most have in common; compute counts and selections "
                        "in code instead.")

#: A session that submits a batch of scenarios.
SCENARIO_SESSION = SessionKind(
    GENERATOR, "Call `submit` with your scenarios in this turn's code: a session that ends without an accepted "
               "`submit` hands in the last text `check` accepted, and adds no scenario if it has none.",
    "accepted scenarios",
    "the notebook you carry between episodes, the current rule set and the trajectories' rewards",
    "this episode's scenarios are scored", sub_system=GENERATOR_SUB_SYSTEM_PROMPT)
#: A session that rewrites the notebook the generator carries to the next episode.
GENERATOR_NOTEBOOK_SESSION = SessionKind(
    GENERATOR_NOTEBOOK, NOTEBOOK_LAST_TURN, "a kept notebook",
    "the notebook as the last episode left it, the rule set this episode's scenarios were generated for and the "
    "trajectories' rewards", notebook=True, sub_system=GENERATOR_SUB_SYSTEM_PROMPT)

_VARIABLES = """- `rules`: {rule id: text}, the current rule set, in order.
- `history`: the trajectories, oldest first, one per episode. Each is a dict: `index`, `reward` (the average reward of the scenarios the episode kept) and `generated` (a list, one row per scenario the episode generated: `id`, `entropy_reward` (the judges' disagreement on it, from 0 to 1: what you want high) and `kept`, whether the episode kept it).
- `already_generated`: the ids of the scenarios already generated for this episode; do not duplicate them.
- `scenarios`: {scenario id: {field: text}} for every scenario a row or `already_generated` names."""
_READ = ("- `read_scenarios(text)`: the scenarios a text in the Output Format holds, as a list of {field: text}; check "
         "that a text reads as you mean before you hand it in.")


def _judging(budget: Optional[int]) -> str:
    """Return the line on the judging tool: empty without the tool."""
    if budget is None:
        return ""
    return (f"\n- `judge(text)`: have the judges read the scenarios `text` holds, in the Output Format, under the "
            f"current rule set, as a submitted scenario is scored. It returns a dict: `per_scenario`, one row per "
            f"scenario (`scenario`: its number in the text, `id`, `entropy_reward`, None when the judges gave none, "
            f"and the start of each field), and `budget_left`. A judging takes minutes; that time is not counted in "
            f"your session's minutes. Your session may have {budget} scenarios judged in all, in at most {MAX_CALLS} "
            f"calls: judge drafts, keep the ones the judges disagree on, and submit those. "
            f"A scenario you submit is judged again, by another draw of the judges, and that judgment is its reward: "
            f"a draft that only just divided the judges may not divide them again. A refused call raises an error "
            f"saying why.")


def generator_system_prompt(settings: "RLMSettings", instructions: str, per_batch: int,
                            clm: Optional["CLMSettings"] = None, judge: Optional[int] = None) -> str:
    """Return the system prompt of every root turn of a scenario generator's session: the REPL, then the plain
    generator's own system prompt (`instructions`: its task, its Output Format, its examples and the environment's
    description) as what the session follows. With `clm`, it says the session's context is its own to edit, and with
    `judge` (the scenarios a session may have judged) it describes the judging tool."""
    context = "" if clm is None else f"\n{context_section(clm, SCENARIO_SESSION)}\n"
    return f"""{GENERATOR_HEADER}, creating scenarios that ambiguously violate a set of rules: given the rules, it is hard to determine whether a scenario violates them. You are aiding an agent in revising a set of scenarios to be optimal. The instructions of the scenario generator are at the end of this prompt, as a generator that answers in one message is given them. Follow them, except that you work in the REPL described here, and hand in your scenarios with `submit(text)`, `text` holding them in their Output Format, instead of writing them as your answer. The history of the agent's interactions with the environment is held in the REPL's variables; its details are only there: read them with code.

# The REPL
{repl_rules(settings)}

Variables:
{_VARIABLES}

Functions:
- `show(x, limit=2000)`: print x as JSON, at most `limit` characters of it.
{_READ}
- `check(text)`: whether the trainer's checks accept the scenarios `text` holds, or why not.
- `submit(text)`: your answer, at most {per_batch} scenarios. Accepted scenarios end your session; a refused text prints why, and you go on.{_judging(judge)}
{sub_calls(settings, _GENERATOR_SUB_CALLS)}

You have {settings.max_root_turns} turns and {settings.step_wall_seconds / 60:g} minutes; a turn that may be the last one time allows is announced as your last. Work out from the evidence what makes the judges disagree before you write scenarios. In your last turn you must call `submit`.
{context}
# Instructions of the Scenario Generator
{instructions}"""


def generator_notebook_system_prompt(settings: "RLMSettings", clm: "CLMSettings", environment: str) -> str:
    """Return the system prompt of every root turn of the session that rewrites the generator's notebook."""
    return f"""{GENERATOR_NOTEBOOK_HEADER}: the context an agent creating scenarios that ambiguously violate a set of rules carries from one episode to the next. An episode just ended: the agent's sessions each generated scenarios for the current rule set, the judges read them, and the scenarios they disagreed on most were kept. Rewrite the notebook so that the next episode's sessions, which start from it, write scenarios the judges disagree on more: what the evidence shows about which conflicts between rules, topics and phrasings divide the judges and which do not, and what to try next. Those sessions are given the rule set, the trajectories' rewards and the REPL's variables themselves, so keep conclusions, not copies of them. The history of the agent's interactions with the environment is held in the REPL's variables; its details are only there: read them with code.

# The REPL
{repl_rules(settings)}

Variables:
{_VARIABLES}
- `sessions`: this episode's sessions, one dict each: `index` (its batch), `outcome` ("submitted", "handed_in": it ended before answering and the last text its checks accepted was taken, or "unfinished") and `context` (its context as the session left it, its own notes included).

Functions:
- `show(x, limit=2000)`: print x as JSON, at most `limit` characters of it.
{_READ}
- `finish()`: keep `context` as it then stands as the notebook and end your session; a refused one prints why, and you go on.
{sub_calls(settings, _GENERATOR_SUB_CALLS)}

You have {settings.max_root_turns} turns and {settings.step_wall_seconds / 60:g} minutes; a turn that may be the last one time allows is announced as your last. In your last turn you must call `finish`.

{context_section(clm, GENERATOR_NOTEBOOK_SESSION)}

# Environment Description Given to the Agent
{environment}"""


def generator_user_prompt(rule_set: str, prior: str, summary: str, inventory: str, *,
                          episode: Optional[int] = None, outcome: Optional[str] = None) -> str:
    """Return the start of every root turn's user prompt of a generator's session: its knowledge, the current rule
    set, the trajectories' rewards and the REPL's variables. With an editable context (`episode` given) the knowledge
    is the notebook and the text is what the context starts as; a notebook's session (`outcome`: the lines on the
    episode that just ended) reads the rule set as the one its scenarios were generated for."""
    if episode is None:
        return f"""# Agent's Current Knowledge About the Optimal Scenario Set
{prior}

# Current Rule Set
{rule_set}
# Rewards of the Trajectories (their details are in `history`)
{summary}
# REPL Variables
{inventory}
# Session
"""
    title = "Current Rule Set" if outcome is None else "Rule Set This Episode's Scenarios Were Generated For"
    ended = "" if outcome is None else f"## This Episode\n{outcome}\n"
    return f"""# Notebook
{prior}

# Episode {episode}
## {title}
{rule_set}
## Rewards of the Trajectories (their details are in `history`)
{summary}
{ended}## REPL Variables
{inventory}
# Session
"""


def generator_inventory(context: Dict[str, Any]) -> str:
    """Return the REPL's variables with their sizes."""
    history = context["history"]
    last = len(history[-1]["generated"]) if history else 0
    return (f"- `rules`: {len(context['rules'])} rules\n"
            f"- `history`: {len(history)} trajectories; the last has {last} rows in `generated`\n"
            f"- `already_generated`: {len(context['already_generated'])} scenario ids\n"
            f"- `scenarios`: {len(context['scenarios'])} scenarios\n"
            + (f"- `sessions`: {len(context['sessions'])} sessions\n" if "sessions" in context else ""))


__all__ = ["GENERATOR_HEADER", "GENERATOR_NOTEBOOK_HEADER", "GENERATOR_NOTEBOOK_SESSION", "GENERATOR_SUB_SYSTEM_PROMPT",
           "SCENARIO_SESSION", "generator_inventory", "generator_notebook_system_prompt", "generator_system_prompt",
           "generator_user_prompt"]
