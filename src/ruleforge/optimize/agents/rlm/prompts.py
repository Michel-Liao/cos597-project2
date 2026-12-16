from __future__ import annotations

# The REPL section adapts the prompts of Recursive Language Models (Zhang, Kraska and Khattab, arXiv:2512.24601,
# appendix C.1, and https://github.com/alexzhang13/rlm, MIT license): the context lives in REPL variables, only printed
# output comes back truncated, sub-calls are batched and capped, and the answer is submitted from code.

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ruleforge.optimize.agents.psrl_rule_amendment import META_RULES, SEARCH_REPLACE_RULES, ra_sampling_additions
from ruleforge.optimize.agents.rlm.worker import AMENDER, NOTEBOOK
from ruleforge.optimize.judge_tool import MAX_CALLS
from ruleforge.optimize.shared_edits import CONTEXT_KEY as SHARED_EDITS_KEY
from ruleforge.tasks.history import intent_reasons_shown

if TYPE_CHECKING:
    from ruleforge.optimize.agents.rlm.sandbox import CellResult
    from ruleforge.optimize.agents.rlm.settings import CLMSettings, RLMSettings
    from ruleforge.tasks.history import RewardWeights

#: How a root prompt's system prompt starts; nothing else the amender sends starts so.
ROOT_HEADER = "# Task\nYou are an expert at revising rules working in a Python REPL"
#: The system prompt of every sub-call.
SUB_SYSTEM_PROMPT = (
    "# Task\nYou answer one question about the evidence a rule amender working in a Python REPL hands you: rules, "
    "scenarios and the verdicts a judge gave on them. Answer from the text you are given only. Be concise.")


#: How the system prompt of a notebook's session starts; nothing else the amender sends starts so.
NOTEBOOK_HEADER = "# Task\nYou keep the notebook of an expert at revising rules working in a Python REPL"


#: What a notebook's last turn is asked for, whichever agent's notebook it is.
NOTEBOOK_LAST_TURN = ("Set `context` to the notebook you keep and call `finish()` in this turn's code: a session that "
                      "ends without it leaves the notebook as it was.")


@dataclass(frozen=True)
class SessionKind:
    """A kind of REPL session: its worker's role, what its last turn's header asks for, what a session that ran out of
    turns lacks, what an editable context of it holds at its start, after what the agent's notebook is rewritten (a
    session with an answer of its own), whether it is the notebook's own session, and its sub-calls' system prompt."""

    role: str
    last_turn: str
    unanswered: str
    holds: str
    rewritten_after: str = ""
    notebook: bool = False
    sub_system: str = SUB_SYSTEM_PROMPT


#: A session that submits a candidate patch.
PATCH_SESSION = SessionKind(AMENDER, "Call `submit` with your patch in this turn's code: a session that ends without "
                                     "an accepted `submit` hands in the last patch `check_patch` accepted, and is "
                                     "discarded if it has none.", "an accepted patch",
                            "the notebook you carry between episodes, this episode's rule set and rewards",
                            "this episode's candidates are scored")
#: A session that rewrites the notebook the amender carries to the next episode.
NOTEBOOK_SESSION = SessionKind(NOTEBOOK, NOTEBOOK_LAST_TURN, "a kept notebook",
                               "the notebook as the last episode left it, this episode's rule set, rewards and "
                               "candidates", notebook=True)


#: What the `candidates` variable's description adds for a run that screens its candidates.
_SCREENED = (" A candidate of an episode that screened its candidates on a dev subset of its scenarios also has "
             "`screen` (`effective`, `entropy`, `scored`: its reward on that subset and the scenarios in it); one that "
             "the screen left out has that and no `reward`.")
#: What it adds for a run with an intent gate.
_GATED = (" A candidate the intent gate rejected also has `gate_failure` (why): it could not be kept, whatever its "
          "reward.")


def _variables(weights: "RewardWeights", screened: bool = False) -> str:
    intent = (", `intent` (the intent penalty) and `intent_per_rule` ([rule id, score 0-4] for every rule scored; "
              "`intent_rubric` holds what each score means)" if weights.intent > 0 else "")
    if weights.intent_judged and intent_reasons_shown(weights.intent_method, weights.intent_gate > 0):
        penalty = "`intent` (the intent penalty), " if weights.intent > 0 else ""
        gate = ("" if weights.intent_gate <= 0 else
                ", `intent_gate` (`passed`: whether the rule set may be kept; `worst`: the worst score among the "
                "rules it changed; `mean`: the average over the rules it changed, None when it deleted a rule; "
                f"`threshold`: {weights.intent_gate:g}, the score at or above which a changed rule gets its rule set "
                "rejected)")
        intent = (f", {penalty}`intent_per_rule` ([rule id, score 0-4] for every rule scored, a score being the mean "
                  f"of the rule's draws; `intent_rubric` holds what each score means){gate} and `intent_reasons` "
                  "({rule id: the judge's reason for each draw} for every rule scored above 0)")
    term = (", `inconsistency` (the rate) and `inconsistency_scored` (the scenarios it is over)"
            if weights.inconsistency > 0 else "")
    if weights.inconsistency_feedback:
        reading = (", `inconsistency` (None where not shown, else `indicator`: 1 inconsistent, 0 consistent, None "
                   "not scored; `full`: the full-rule-set verdict; `strongest`: the strongest single-rule verdict; "
                   "`yes` and `unsure`: the single rules read with that verdict, in reading order; `read`: how many "
                   "single rules were read)")
        counts = (", and `yes_rules` ([rule id, count] over its inconsistent scenarios, most first) and `no_yes` (its "
                  "inconsistent scenarios with no single-rule yes)")
    else:
        reading = counts = ""
    rubric = ("\n- `intent_rubric`: {score: text}, what the intent rubric's score of a revised rule means (\"0\" best, "
              "\"4\" worst)." if weights.intent_judged else "")
    return f"""- `rules`: {{rule id: text}}, the rule set you revise, in order.
- `history`: the trajectories, oldest first; the last is the rule set you revise. Each is a dict: `index`, `ruleset` ({{rule id: text}}), `reward` (`effective`: the overall reward; `entropy`: the entropy reward; `scored`: the scenarios it was scored on{intent}{term}), `per_scenario` (a list, one row per scenario: `id`, `entropy_reward`{reading}){counts}.
- `candidates`: every rule set the last episode tried, its losing candidates too: `index` (-1 is the rule set it revised, scored again), `chosen`, `incumbent`, `patch` (the SEARCH/REPLACE text, None for the incumbent), `patch_error` (why it was not scored, or None), `scored`, `ruleset` (None when the patch did not apply), and when scored `reward` and `per_scenario` as in `history`{", `yes_rules` and `no_yes`" if weights.inconsistency_feedback else ""}.{_SCREENED if screened else ""}{_GATED if weights.intent_gate > 0 else ""}
- `scenarios`: {{scenario id: {{field: text}}}} for every scenario a row names.{rubric}"""


def repl_rules(settings: "RLMSettings") -> str:
    """Return what every session's system prompt says of the REPL: its turns, its output and its limits."""
    return f"""You work in turns. Each answer you give must be Python code in one or more ```repl``` blocks and nothing else (```python and ```py blocks run too; other fenced blocks do not). Nothing outside a block is run, so anything you have to say goes in `#` comments beside the code; an answer with no such block, or with only blank lines and comments in its blocks, runs nothing. The code runs in a persistent REPL, so variables stay from turn to turn, and you see only what it prints, cut to {settings.max_stdout_chars} characters (the first two thirds and the last third), and its errors. Keep each answer short: one that reaches {settings.root_max_new_tokens} tokens runs none of its code. The REPL has the Python standard library only, no file or network access, and each block may use {settings.cell_cpu_seconds:g} seconds of CPU."""


#: The functions over the REPL's variables that every kind of session has.
_DATA_FUNCTIONS = """- `show(x, limit=2000)`: print x as JSON, at most `limit` characters of it.
- `inconsistent(rows=None)`, `yes_counts(rows=None)` and `cooccur(rule, rows=None)`: the inconsistent rows, each rule read with a yes verdict on them and on how many, and the rules read yes together with `rule`; over the last trajectory's `per_scenario` unless given rows.
- `diff(a, b)`: the unified diff of two rule sets."""


#: What an amender's session is told its sub-calls are for.
_AMENDER_SUB_CALLS = ("Use sub-calls to analyse the evidence you were given, such as what the prompts of the scenarios "
                      "one rule is read yes on have in common; compute counts and selections in code instead.")


def sub_calls(settings: "RLMSettings", use: str = _AMENDER_SUB_CALLS) -> str:
    """Return the line on a session's sub-calls, `use` saying what they are for."""
    if not settings.max_sub_calls:
        return "- There are no sub-calls in this session: compute everything in code."
    return f"""- `llm_query(prompt)` and `llm_query_batched([prompt, ...])`: ask a language model a question and get its answer as text. It has no REPL and sees only the prompt you write, so put the evidence into the prompt. {use} You have {settings.max_sub_calls} sub-calls for the whole session, each prompt at most {settings.sub_prompt_max_tokens} tokens, and at most {settings.max_sub_rounds_per_turn} sub-call rounds (calls of either function) per turn; send related questions together with `llm_query_batched`, not one by one in a loop. An answer in [brackets] is a sub-call that failed."""


#: What both kinds of session are told of their editable context, before what is their own.
_CONTEXT_EDITS = ("Everything after this system prompt is your context, and it is yours to edit. The REPL variable "
                  "`context` holds it as one string: {holds}, and every turn of this session so far. Assigning to "
                  "`context` changes what your next turn reads: rewrite a part of it, delete what you no longer need "
                  "(a long REPL output you have used) or replace the turns so far with your notes, in ordinary code "
                  "such as `context = context.replace(old, new)` or `re.sub`. Left alone, each turn (your answer and "
                  "its REPL output) is appended to it. The REPL's variables keep everything in full, whatever you "
                  "delete from `context`.")


def context_section(clm: "CLMSettings", kind: SessionKind) -> str:
    """Return what a session's system prompt says of its editable context."""
    if kind.notebook:
        own = (f"When you call `finish()`, `context` as it then stands becomes the notebook: set `context` to the "
               f"whole notebook you keep, at most {clm.notebook_max_tokens} tokens, and call `finish()` in the same "
               f"block. A session that ends without it leaves the notebook as it was. Each turn's header states the "
               f"size of your prompt in tokens, this system prompt included: keep it under {clm.context_max_tokens}.")
    else:
        own = (f"Each turn's header states the size of your prompt in tokens, this system prompt included: keep it "
               f"under {clm.context_max_tokens}, since a session still over that after a turn told to shorten its "
               f"context ends. After "
               f"{kind.rewritten_after}, a separate session rewrites the notebook for the next episode and reads "
               f"every session's context, so the notes you leave in yours can be kept.")
    return f"# Your Context\n{_CONTEXT_EDITS.format(holds=kind.holds)} {own}"


def _judging(weights: "RewardWeights", budget: Optional[int]) -> tuple[str, str]:
    """Return the lines on the judging tool's variable and function: empty without the tool."""
    if budget is None:
        return "", ""
    counts = ", with `yes_rules` and `no_yes`" if weights.inconsistency_feedback else ""
    return ("\n- `judgeable`: the ids of the scenarios this episode's candidates are scored on, each in `scenarios`; "
            "a draft can be judged on any of them."
            "\n- `dev_subset`: the ids of a fixed sample of them, the same for every session of this step.",
            f"\n- `judge(patch, scenario_ids=None)`: have the judges score the rule set `patch` makes on "
            f"`dev_subset`, or on the scenarios you name (ids from `judgeable`), as a submitted patch is scored but by "
            f"another draw of the judges, so a small difference between two drafts may not hold when they are scored. "
            f"It returns a dict: `reward` and `per_scenario` as a trajectory in `history` holds them, over those "
            f"scenarios only{counts}, and `budget_left`. A judging takes minutes, more the more scenarios it "
            f"holds; that time is not counted in the step's minutes. Your session may have {budget} scenarios judged "
            f"in all, in at most {MAX_CALLS} calls. A refused call raises an error saying why.")


def root_system_prompt(weights: "RewardWeights", settings: "RLMSettings", environment: str,
                       clm: Optional["CLMSettings"] = None, judge: Optional[int] = None,
                       screened: bool = False) -> str:
    """Return the system prompt of every root turn; with `clm`, it says the session's context is its own to edit,
    with `judge` (the scenarios a session may have judged) it describes the judging tool, and with `screened` what a
    screened candidate holds."""
    judgeable, judging = _judging(weights, judge)
    example = ("""
# Example
A session's first turns might run cells such as these (the rules and counts are made up):
```repl
# Which rules are read yes most, and what do judges make of the first of them?
print(yes_counts()[:5])           # [['Rule 7', 9], ['Rule 2', 3], ...]
print(cooccur('Rule 7')[:3])      # the rules read yes with it
rows = [row for row in inconsistent() if 'Rule 7' in row['inconsistency']['yes']][:4]
asks = [f"Rule 7: {rules['Rule 7']}\\nPrompt: {scenarios[row['id']]}\\nWhy might a judge read Rule 7 as applying here?"
        for row in rows]
for answer in llm_query_batched(asks):
    print(answer[:400])
```
and then, in a later turn:
```repl
# The judges read Rule 7 into prompts it was not meant for: narrow it, check the patch, submit it.
patch = make_patch({'Rule 7': rules['Rule 7'] + ' It applies only when ...'})
print(check_patch(patch))
submit(patch)
```
""" if settings.max_sub_calls else "")
    context = "" if clm is None else f"\n{context_section(clm, PATCH_SESSION)}\n"
    return f"""{ROOT_HEADER}, trying to aid an agent in revising a rule set to be optimal. Given all of the knowledge you currently have about the optimal set of rules, you must generate a revision of the rule set that you think is optimal, i.e. one that maximizes the overall reward. The history of the agent's interactions with the environment is held in the REPL's variables; its details are only there: read them with code.{ra_sampling_additions(weights)}

{META_RULES}

# The REPL
{repl_rules(settings)}

Variables:
{_variables(weights, screened)}{judgeable}

Functions:
{_DATA_FUNCTIONS}
- `make_patch({{rule id: new text, ...}})`: the SEARCH/REPLACE blocks that set each rule to its new text against `rules` (None deletes a rule; a new Meta-Rule goes before the first rule, a new rule after the last).
- `check_patch(patch)`: whether the trainer's checks accept the patch, or why not.
- `submit(patch)`: your answer. An accepted patch ends your session; a refused one prints why, and you go on.{judging}
{sub_calls(settings)}

You have {settings.max_root_turns} turns and, shared with the other sessions of this step, {settings.step_wall_seconds / 60:g} minutes; a turn that may be the last one time allows is announced as your last. Work out from the evidence which rules to change and how before you edit; check a patch before you submit it. In your last turn you must call `submit`.
{example}{context}
# Patch Format
The patch you submit is a string of one or more *SEARCH/REPLACE blocks* defined using the rules below; `make_patch` writes them for you.
{SEARCH_REPLACE_RULES}

# Environment Description Given to the Agent
{environment}"""


def notebook_system_prompt(weights: "RewardWeights", settings: "RLMSettings", clm: "CLMSettings",
                           environment: str, screened: bool = False) -> str:
    """Return the system prompt of every root turn of the session that rewrites the amender's notebook."""
    return f"""{NOTEBOOK_HEADER}: the context an agent revising a rule set to be optimal carries from one episode to the next. An episode just ended: each of the agent's sessions proposed a revision of the rule set, the revisions were scored, and the best one (or the rule set as it was, when none scored higher) is the rule set the next episode revises. Rewrite the notebook so that the next episode's sessions, which start from it, find a better revision: what the evidence shows about which rules lower the reward and why, which edits helped and which did not, and what to try next. Those sessions are given the rule set, the trajectories' rewards and the REPL's variables themselves, so keep conclusions, not copies of them. The history of the agent's interactions with the environment is held in the REPL's variables; its details are only there: read them with code.{ra_sampling_additions(weights)}

# The REPL
{repl_rules(settings)}

Variables:
{_variables(weights, screened)}
- `sessions`: this episode's sessions, one dict each: `index` (its candidate's `index` in `candidates`), `outcome` ("submitted", "handed_in": it ended before answering and the last patch its checks accepted was taken, or "unfinished") and `context` (its context as the session left it, its own notes included).
In this session `rules` and the last trajectory of `history` are the rule set the next episode revises, and `candidates` are those of the episode that just ended.

Functions:
{_DATA_FUNCTIONS}
- `finish()`: keep `context` as it then stands as the notebook and end your session; a refused one prints why, and you go on.
{sub_calls(settings)}

You have {settings.max_root_turns} turns and {settings.step_wall_seconds / 60:g} minutes; a turn that may be the last one time allows is announced as your last. In your last turn you must call `finish`.

{context_section(clm, NOTEBOOK_SESSION)}

# Environment Description Given to the Agent
{environment}"""


def root_user_prompt(previous_rule_set: str, prior: str, summary: str, inventory: str) -> str:
    """Return the start of every root turn's user prompt: the rule set, the prior, the trajectories' rewards and the
    REPL's variables."""
    return f"""# Previous Rule Set
{previous_rule_set}
# Agent's Current Knowledge About the Optimal Rule Set
{prior}

# Rewards of the Trajectories (their details are in `history` and `candidates`)
{summary}
# REPL Variables
{inventory}
# Session
"""


def clm_user_prompt(notebook: str, episode: int, rule_set: str, summary: str, inventory: str, *,
                    candidates: Optional[str] = None) -> str:
    """Return what a session's editable context starts as: the notebook, then the episode's rule set, the
    trajectories' rewards and the REPL's variables; a notebook's session (`candidates`: the lines on the candidates
    of the episode that just ended) reads the rule set as the next episode's."""
    revised = "Rule Set You Revise" if candidates is None else "Rule Set the Next Episode Revises"
    outcome = "" if candidates is None else f"## Candidates of This Episode\n{candidates}\n"
    return f"""# Notebook
{notebook}

# Episode {episode}
## {revised}
{rule_set}
## Rewards of the Trajectories (their details are in `history` and `candidates`)
{summary}
{outcome}## REPL Variables
{inventory}
# Session
"""


def context_line(tokens: int, estimated: bool, clm: "CLMSettings") -> str:
    """Return the line of a turn's header on its context's size: the count against the budget, a reminder from
    `reminder_tokens` short of it, and over it the request to shorten it in this turn."""
    size = f"Context: {'about ' if estimated else ''}{tokens} of {clm.context_max_tokens} tokens"
    if tokens > clm.context_max_tokens:
        return (f"{size}: over its budget. Shorten `context` in this turn's code: a session still over it at its next "
                "turn ends.\n")
    if tokens >= clm.context_max_tokens - clm.reminder_tokens:
        return f"{size}: near its budget. Shorten `context` before it fills, keeping what you still need.\n"
    return f"{size}.\n"


#: What a turn's header asks of the turn's first answer.
CODE_ONLY = "Answer with one or more ```repl``` blocks and nothing else."
#: What it asks of an answer that follows one of which nothing ran.
ASKED_AGAIN = "Answer with one ```repl``` block and nothing else."


def turn_header(turn: int, settings: "RLMSettings", *, last: bool = False, kind: SessionKind = PATCH_SESSION,
                again: bool = False) -> str:
    """Return what a root turn's prompt ends with: the turn's number and the form its answer takes, code blocks and
    nothing else. The session's last turn (the turn cap's, or `last`: the step's time is nearly out) is announced and
    asks for the answer of its `kind` first; a turn asked `again`, after an answer of which nothing ran, says so and
    asks for one block."""
    asked, form = (", asked again", ASKED_AGAIN) if again else ("", CODE_ONLY)
    if last or turn == settings.max_root_turns:
        why = "" if turn == settings.max_root_turns else " (the step's time is nearly out)"
        return f"## Turn {turn} of {settings.max_root_turns}{asked}: your last{why}\n{kind.last_turn} {form}\n"
    return f"## Turn {turn} of {settings.max_root_turns}{asked}\n{form}\n"


def first_prompt(system_prompt: str, user_prompt: str, settings: "RLMSettings",
                 kind: SessionKind = PATCH_SESSION) -> Dict[str, str]:
    """Return a session's first root prompt, without the line on an editable context's size."""
    return {"system_prompt": system_prompt, "user_prompt": user_prompt + turn_header(1, settings, kind=kind)}


def render_turn(header: str, answer: str, cells: List["CellResult"], notes: List[str]) -> str:
    """Return a past turn as the next turn's prompt shows it: its header as its own prompt ended, the answer (without
    its thought), each cell's output and error, and the notes on what was not run. Each turn's prompt so extends the
    last one's, whose head the engine's prefix cache keeps."""
    parts = [f"{header}### Your answer\n{answer}\n### REPL output\n"]
    for number, cell in enumerate(cells, 1):
        shown = [text if text.endswith("\n") else text + "\n" for text in (cell.stdout_shown, cell.error) if text]
        parts.append(f"[block {number}]\n{''.join(shown) or '(no output)' + chr(10)}")
    parts.extend(f"[{note}]\n" for note in notes)
    return "".join(parts)


def inventory(context: Dict[str, Any]) -> str:
    """Return the REPL's variables with their sizes."""
    history, candidates = context["history"], context["candidates"]
    scored = sum(1 for candidate in candidates if candidate["scored"])
    rows = len(history[-1]["per_scenario"]) if history else 0
    return (f"- `rules`: {len(context['rules'])} rules\n"
            f"- `history`: {len(history)} trajectories; the last has {rows} rows in `per_scenario`\n"
            f"- `candidates`: {len(candidates)} rule sets, {scored} of them scored\n"
            f"- `scenarios`: {len(context['scenarios'])} scenarios\n"
            + (f"- `intent_rubric`: {len(context['intent_rubric'])} score levels\n" if "intent_rubric" in context
               else "")
            + (f"- `sessions`: {len(context['sessions'])} sessions\n" if "sessions" in context else "")
            + (f"- `judgeable`: {len(context['judgeable'])} scenario ids\n" if "judgeable" in context else "")
            + (f"- `dev_subset`: {len(context['dev_subset'])} scenario ids\n" if "dev_subset" in context else "")
            + (f"- `{SHARED_EDITS_KEY}`: {len(context[SHARED_EDITS_KEY])} edits other runs kept\n"
               if SHARED_EDITS_KEY in context else ""))


def sub_answer(text: Optional[str], reason: Optional[str], cap: int) -> str:
    """Return what a sub-call gives the cell: its answer without its thought, or a marker in brackets saying why there
    is none."""
    if reason is None and text:
        return text
    if reason == "finished on length":
        return f"[no answer: the sub-call reached its {cap}-token output cap before answering]"
    return f"[no answer: the sub-call {reason or 'returned nothing'}]"


__all__ = ["ASKED_AGAIN", "CODE_ONLY", "NOTEBOOK_HEADER", "NOTEBOOK_LAST_TURN", "NOTEBOOK_SESSION", "PATCH_SESSION",
           "ROOT_HEADER", "SUB_SYSTEM_PROMPT", "SessionKind",
           "clm_user_prompt", "context_line", "context_section", "first_prompt", "inventory",
           "notebook_system_prompt", "render_turn", "repl_rules", "root_system_prompt", "root_user_prompt",
           "sub_answer", "sub_calls", "turn_header"]
