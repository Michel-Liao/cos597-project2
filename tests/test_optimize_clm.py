from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
from omegaconf import OmegaConf

from ruleforge.cli import optimize as cli_optimize
from ruleforge.core.constants import (NOTEBOOK_TRACE_FNAME, POSTERIOR_SAMPLING_TRACE_FNAME, PRIOR_FNAME,
                                      PRIOR_TRACE_FNAME, RLM_TRACE_FNAME)
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize.agents.rlm import CLMSettings, RLMRuleAmendment, session as rlm_session, worker
from ruleforge.optimize.agents.rlm.context import candidates_summary
from ruleforge.optimize.agents.rlm.loop import CONTEXT_BUDGET, RLMSampler, RLMTrace, Sample, call_seed
from ruleforge.optimize.agents.rlm.prompts import (ASKED_AGAIN, CODE_ONLY, NOTEBOOK_HEADER, NOTEBOOK_SESSION,
                                                   PATCH_SESSION, ROOT_HEADER, SessionKind, clm_user_prompt,
                                                   context_line, context_section, first_prompt, inventory,
                                                   notebook_system_prompt, repl_rules, root_system_prompt,
                                                   turn_header)
from ruleforge.optimize.agents.rlm.sandbox import MAX_TEXT_CHARS, REPL_ENDED, SandboxLimits, malformed, run_cells
from ruleforge.optimize.config import CLM_KEYS, RLM_KEYS, UNSET_KEYS
from ruleforge.optimize.judging import ValidatedJudge
from ruleforge.optimize.replay import amender_at, run_config
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.trainer import check_run_inputs
from ruleforge.tasks.spec import build_task_spec
from tests.support.rlm import (NOTE, NOTEBOOK, PlainProcessTransport, RecordedModel, RLMScript, ScriptedModel,
                               ThreadTransport, is_root, outcome, repl, strip_timings, turn_of)
from tests.support.scripted import ScriptedJudge
from tests.test_optimize_inconsistency import OPTIMIZE, SEED_FILES
from tests.test_optimize_inconsistency_v2 import FEEDBACK, composed, run
from tests.test_optimize_rlm import CONTEXT, PATCH, SETTINGS, by_turn, rows
from tests.test_optimize_rlm_sandbox import Asked, Scripted, done
from tests.test_optimize_rlm_worker import INIT, Loopback, Parent

CLM = CLMSettings(context_max_tokens=4000, reminder_tokens=500, notebook_max_tokens=1000, notebook_max_root_turns=2)
#: Budgets small enough for a cell to cross.
TIGHT = CLMSettings(context_max_tokens=1000, reminder_tokens=100, notebook_max_tokens=500)
#: sha256 of `root_system_prompt(FEEDBACK, SETTINGS, "ENVIRONMENT")`: the REPL amender's root system prompt with no
#: editable context.
PLAIN_ROOT_SHA256 = "77d59a8d188bf89f0bba513d7d52ecc689e247c17559e22b7e5cee7918750121"
OVER = ": over its budget. Shorten `context` in this turn's code: a session still over it at its next turn ends.\n"
NEAR = ": near its budget. Shorten `context` before it fills, keeping what you still need.\n"


@pytest.fixture
def fake_sandbox(monkeypatch):
    """The REPL amender on the test-only thread fake, its preflight skipped."""
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)


def tildes(prompt: Dict[str, str]) -> Tuple[int, None]:
    """A tokenizer counting a user prompt's tildes, so that a cell sets its context's size exactly."""
    return prompt["user_prompt"].count("~"), None


def estimate(context: str, system_prompt: str = ROOT_HEADER) -> int:
    return -(-len(context + system_prompt) // 4)


# The settings


def recorded(**settings: Any) -> Dict[str, Any]:
    config = OptimizeConfig(rule_amendment=RAConfig(inconsistency_weight=0.25, **settings))
    return OmegaConf.to_container(config.to_config(task="modelspec", rules="r.jsonl", seeds={
        "good": "g.jsonl", "bad": "b.jsonl"}))["rule_amendment"]


def test_with_the_editable_context_off_a_run_records_none_of_its_keys_and_with_it_on_every_budget():
    off, amender_only = recorded(), recorded(rlm=True)
    on = recorded(rlm=True, clm=True, clm_reminder_tokens=1024)
    assert not {"clm", *CLM_KEYS} & (set(off) | set(amender_only))
    assert on == {**amender_only, "clm": True, **{key: getattr(RAConfig(), key) for key in CLM_KEYS},
                  "clm_reminder_tokens": 1024}
    assert CLM_KEYS == ("clm_context_max_tokens", "clm_reminder_tokens", "clm_notebook_max_tokens",
                        "clm_notebook_max_root_turns")
    assert UNSET_KEYS["rule_amendment"]["clm"] is False
    assert [item.name for item in dataclasses.fields(CLMSettings)] == [key[len("clm_"):] for key in CLM_KEYS]


def test_a_sweep_adds_the_editable_context_s_keys_named_in_the_config_s_order_after_the_repl_amender_s():
    named = [key for key in cli_optimize.UNNAMED_SETTINGS if key.startswith("rule_amendment.clm")]
    assert named == ["rule_amendment.clm", *(f"rule_amendment.{key}" for key in CLM_KEYS)]
    assert cli_optimize.UNNAMED_SETTINGS.index("rule_amendment.clm") == 1 + cli_optimize.UNNAMED_SETTINGS.index(
        f"rule_amendment.{RLM_KEYS[-1]}")
    assert cli_optimize._adding("rule_amendment.clm_reminder_tokens") == "++"


def test_the_named_config_is_openai_inconsistency_v2_rlm_with_the_editable_context_on():
    first, second = (composed("modelspec/openai_inconsistency_v2_rlm"),
                     composed("modelspec/openai_inconsistency_v2_rlm_clm"))
    assert second["task_name"] == "openai_inconsistency_v2_rlm_clm"
    assert second["rule_amendment"] == {**first["rule_amendment"], "clm": True,
                                        **{key: getattr(RAConfig(), key) for key in CLM_KEYS}}
    assert {**second, "task_name": None, "rule_amendment": None} == {**first, "task_name": None,
                                                                     "rule_amendment": None}
    assert CLMSettings.from_config(OmegaConf.create(second["rule_amendment"])) == CLMSettings()
    assert CLMSettings.from_config(OmegaConf.create(first["rule_amendment"])) is None


def test_one_budget_of_the_named_config_overrides_alone_and_converts_to_the_dataclass():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
            config = compose(config_name="config", overrides=["task=modelspec/openai_inconsistency_v2_rlm_clm",
                                                               "rule_amendment.clm_notebook_max_root_turns=2"])
    finally:
        GlobalHydra.instance().clear()
    amendment = OmegaConf.to_container(config.rule_amendment)
    built = RAConfig(**{key: value for key, value in amendment.items() if key != "initial_rule_set_path"})
    assert (built.clm, built.clm_notebook_max_root_turns) == (True, 2)
    assert CLMSettings.from_config(config.rule_amendment) == CLMSettings(notebook_max_root_turns=2)


@pytest.mark.parametrize("given, match", [
    ({"context_max_tokens": 0}, "clm_context_max_tokens=0: it must be a whole number of at least 1"),
    ({"reminder_tokens": True}, "clm_reminder_tokens=True"),
    ({"notebook_max_tokens": -1}, "clm_notebook_max_tokens=-1"),
    ({"notebook_max_root_turns": 1.5}, "clm_notebook_max_root_turns=1.5"),
    ({"notebook_max_root_turns": "4"}, "clm_notebook_max_root_turns='4'"),
    ({"reminder_tokens": 32768}, "clm_reminder_tokens=32768: it must be below clm_context_max_tokens=32768"),
    ({"context_max_tokens": 8192}, "clm_notebook_max_tokens=8192: it must be below clm_context_max_tokens=8192"),
])
def test_a_budget_out_of_its_range_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        CLMSettings(**given)


def test_the_budgets_read_a_config_s_keys_its_defaults_for_the_rest_and_none_with_the_context_off():
    assert CLMSettings.from_config({}) is None
    assert CLMSettings.from_config({"rlm": True, "clm": False, "clm_reminder_tokens": 0}) is None
    settings = CLMSettings.from_config({"rlm": True, "clm": True, "clm_reminder_tokens": 512,
                                        "clm_notebook_max_tokens": None})
    assert settings == CLMSettings(reminder_tokens=512)
    assert settings.record() == {"context_max_tokens": 32768, "reminder_tokens": 512, "notebook_max_tokens": 8192,
                                 "notebook_max_root_turns": 4}
    with pytest.raises(ValueError, match="clm_reminder_tokens=0"):
        CLMSettings.from_config({"rlm": True, "clm": True, "clm_reminder_tokens": 0})


def test_the_editable_context_without_the_repl_amender_is_refused():
    with pytest.raises(ValueError, match="rule_amendment.clm=true edits a REPL agent's context: set "
                                         "rule_amendment.rlm=true too"):
        CLMSettings.from_config({"clm": True})
    with pytest.raises(ValueError, match="set rule_amendment.rlm=true too"):
        CLMSettings.from_config(OmegaConf.create({"clm": True, "rlm": False}))


def test_a_run_s_inputs_are_refused_before_it_starts_when_the_context_s_settings_do_not_hold(tmp_path):
    rules = OPTIMIZE / "rules.jsonl"

    def config(**amender: Any):
        return OptimizeConfig(rule_amendment=RAConfig(**amender)).to_config(task="modelspec", rules=rules,
                                                                           seeds=SEED_FILES)

    assert isinstance(check_run_inputs(config(rlm=True, clm=True), rules).rewards, RewardSettings)
    with pytest.raises(ValueError, match="set rule_amendment.rlm=true too"):
        check_run_inputs(config(clm=True), rules)
    with pytest.raises(ValueError, match="clm_notebook_max_root_turns=0"):
        check_run_inputs(config(rlm=True, clm=True, clm_notebook_max_root_turns=0), rules)
    with pytest.raises(ValueError, match="set rule_amendment.rlm=true too"):
        run(tmp_path / "run", clm=True)
    assert not (tmp_path / "run" / "episode_0").exists()


# The prompts


def test_with_the_editable_context_off_the_root_system_prompt_is_the_repl_amender_s_byte_for_byte():
    off = root_system_prompt(FEEDBACK, SETTINGS, "ENVIRONMENT")
    assert off == root_system_prompt(FEEDBACK, SETTINGS, "ENVIRONMENT", None)
    assert hashlib.sha256(off.encode("utf-8")).hexdigest() == PLAIN_ROOT_SHA256
    assert "`context`" not in off and "# Your Context" not in off


def test_with_the_editable_context_on_the_root_system_prompt_gains_the_section_on_it_and_nothing_else():
    off, on = root_system_prompt(FEEDBACK, SETTINGS, "ENVIRONMENT"), root_system_prompt(FEEDBACK, SETTINGS,
                                                                                        "ENVIRONMENT", CLM)
    section = context_section(CLM, PATCH_SESSION)
    assert on.replace(f"\n{section}\n", "") == off and on.count(section) == 1
    assert on.index("# The REPL\n") < on.index(section) < on.index("# Patch Format\n")
    assert section.startswith("# Your Context\nEverything after this system prompt is your context")
    assert "The REPL variable `context` holds it as one string: the notebook you carry between episodes" in section
    assert "keep it under 4000, since a session still over that after a turn told to shorten its context ends" in section
    assert "a separate session rewrites the notebook for the next episode and reads every session's context" in section


def test_the_notebook_s_system_prompt_states_its_task_the_repl_and_finish_in_place_of_the_patch():
    text = notebook_system_prompt(FEEDBACK, SETTINGS, CLM, "ENVIRONMENT")
    assert text.startswith(NOTEBOOK_HEADER) and not text.startswith(ROOT_HEADER)
    assert f"# The REPL\n{repl_rules(SETTINGS)}\n" in text
    assert text.endswith("# Environment Description Given to the Agent\nENVIRONMENT")
    assert "- `sessions`: this episode's sessions, one dict each: `index`" in text
    assert "- `finish()`: keep `context` as it then stands as the notebook and end your session" in text
    assert not any(name in text for name in ("`submit", "make_patch", "check_patch", "# Patch Format"))
    assert "You have 3 turns and 10 minutes" in text and "In your last turn you must call `finish`." in text
    assert "You have 4 sub-calls for the whole session" in text and "`indicator`: 1 inconsistent" in text
    section = context_section(CLM, NOTEBOOK_SESSION)
    assert f"\n\n{section}\n\n# Environment Description" in text and section != context_section(CLM, PATCH_SESSION)
    assert "the notebook as the last episode left it, this episode's rule set, rewards and candidates" in section
    assert "set `context` to the whole notebook you keep, at most 1000 tokens, and call `finish()` in the same " \
           "block" in section and "keep it under 4000." in section
    assert "There are no sub-calls" in notebook_system_prompt(FEEDBACK, dataclasses.replace(
        SETTINGS, max_sub_calls=0), CLM, "")
    assert (RLMScript.kind(text), RLMScript.kind(root_system_prompt(FEEDBACK, SETTINGS, "", CLM))) == (
        "rlm_notebook", "rlm_root")


def test_a_context_starts_with_the_notebook_the_rule_set_the_rewards_and_the_repl_s_variables():
    given = ("NOTES", 3, "Rule 1: x", "Trajectory 0: r\n", "- `rules`: 1 rules\n")
    rewards = "## Rewards of the Trajectories (their details are in `history` and `candidates`)\nTrajectory 0: r\n\n"
    assert clm_user_prompt(*given) == (
        "# Notebook\nNOTES\n\n# Episode 3\n## Rule Set You Revise\nRule 1: x\n" + rewards
        + "## REPL Variables\n- `rules`: 1 rules\n\n# Session\n")
    assert clm_user_prompt(*given, candidates="Candidate 0: total reward 1.0 (kept)\n") == (
        "# Notebook\nNOTES\n\n# Episode 3\n## Rule Set the Next Episode Revises\nRule 1: x\n" + rewards
        + "## Candidates of This Episode\nCandidate 0: total reward 1.0 (kept)\n\n"
        + "## REPL Variables\n- `rules`: 1 rules\n\n# Session\n")


def test_a_turn_s_header_states_the_context_s_size_reminds_near_its_budget_and_asks_to_shorten_over_it():
    assert context_line(899, False, TIGHT) == "Context: 899 of 1000 tokens.\n"
    assert context_line(1, True, TIGHT) == "Context: about 1 of 1000 tokens.\n"
    assert context_line(901, False, TIGHT) == context_line(1000, False, TIGHT).replace("1000 of", "901 of") == (
        f"Context: 901 of 1000 tokens{NEAR}")
    assert context_line(1001, False, TIGHT) == f"Context: 1001 of 1000 tokens{OVER}"
    assert context_line(1001, True, TIGHT) == f"Context: about 1001 of 1000 tokens{OVER}"
    assert context_line(950, True, TIGHT) == f"Context: about 950 of 1000 tokens{NEAR}"


def test_a_session_s_last_turn_asks_for_the_answer_of_its_kind():
    asked = ("Set `context` to the notebook you keep and call `finish()` in this turn's code: a session that ends "
             f"without it leaves the notebook as it was. {CODE_ONLY}\n")
    assert turn_header(3, SETTINGS, kind=NOTEBOOK_SESSION) == f"## Turn 3 of 3: your last\n{asked}"
    assert turn_header(2, SETTINGS, last=True, kind=NOTEBOOK_SESSION) == (
        f"## Turn 2 of 3: your last (the step's time is nearly out)\n{asked}")
    assert turn_header(1, SETTINGS, kind=NOTEBOOK_SESSION) == turn_header(1, SETTINGS) == (
        f"## Turn 1 of 3\n{CODE_ONLY}\n")
    assert turn_header(3, SETTINGS, kind=PATCH_SESSION) == turn_header(3, SETTINGS)
    one_turn = dataclasses.replace(SETTINGS, max_root_turns=1)
    assert first_prompt("S", "U\n", one_turn, NOTEBOOK_SESSION) == {
        "system_prompt": "S", "user_prompt": f"U\n## Turn 1 of 1: your last\n{asked}"}
    assert first_prompt("S", "U\n", one_turn) == first_prompt("S", "U\n", one_turn, PATCH_SESSION) == {
        "system_prompt": "S", "user_prompt": "U\n" + turn_header(1, one_turn)}
    assert (PATCH_SESSION.role, PATCH_SESSION.unanswered) == (worker.AMENDER, "an accepted patch")
    assert (NOTEBOOK_SESSION.role, NOTEBOOK_SESSION.unanswered) == (worker.NOTEBOOK, "a kept notebook")


def test_the_variables_sizes_count_the_sessions_only_where_the_repl_holds_them():
    assert "sessions" not in inventory(CONTEXT)
    assert inventory({**CONTEXT, "sessions": [{}, {}]}) == inventory(CONTEXT) + "- `sessions`: 2 sessions\n"


def test_each_candidate_of_the_episode_is_a_line_with_its_reward_or_why_it_was_not_scored():
    def candidate(index: int, **fields: Any) -> Dict[str, Any]:
        return {"index": index, "incumbent": index == -1, "scored": False, "chosen": False, "patch_error": None,
                **fields}

    candidates = [candidate(0, patch_error="the patch did not apply\nits second line"),
                  candidate(1, scored=True, chosen=True, reward={"effective": 0.5}),
                  candidate(2), candidate(3, patch_error=""),
                  candidate(-1, scored=True, reward={"effective": 0.25})]
    assert candidates_summary({"candidates": candidates}) == (
        "Candidate 0: not scored: the patch did not apply\n"
        "Candidate 1: total reward 0.5 (kept)\n"
        "Candidate 2: not scored: no reward recorded\n"
        "Candidate 3: not scored: no reward recorded\n"
        "The rule set as it was: total reward 0.25\n")
    assert candidates_summary({"candidates": [candidate(-1, scored=True, chosen=True, reward={"effective": 1})]}) == (
        "The rule set as it was: total reward 1 (kept)\n")
    assert candidates_summary({"candidates": []}) == ""


# The worker


def test_a_notebook_s_session_has_finish_and_the_sessions_in_place_of_the_patch_functions():
    patching = {"make_patch", "check_patch", "submit"}
    amender = worker.helpers({**worker_context(), "sessions": [{"index": 0}]}, Parent())
    notebook = worker.helpers({**worker_context(), "sessions": [{"index": 0}]}, Parent(), role=worker.NOTEBOOK,
                              namespace={})
    assert patching <= set(amender) and "finish" not in amender
    assert set(notebook) == set(amender) - patching | {"finish"} and notebook["sessions"] == [{"index": 0}]
    assert set(worker.helpers(worker_context(), Parent(), role=worker.AMENDER)) == set(amender) - {"sessions"}
    assert (worker.AMENDER, worker.NOTEBOOK) == ("amender", "notebook")


def worker_context() -> Dict[str, Any]:
    return dict(INIT["context"])


def test_finish_asks_the_parent_to_keep_the_context_as_it_stands_and_an_accepted_one_ends_the_cell(capsys):
    parent = Parent(submit=lambda payload: {"accepted": payload["patch"] == "good", "message": "why"})
    namespace: Dict[str, Any] = {"context": "bad"}
    finish = worker.helpers(worker_context(), parent, role=worker.NOTEBOOK, namespace=namespace)["finish"]
    assert finish() is False and capsys.readouterr().out == "finish refused: why\n"
    namespace["context"] = "good"
    with pytest.raises(worker.Submitted) as ended:
        finish()
    assert ended.value.patch == "good"
    assert parent.requests == [("submit", {"patch": "bad"}), ("submit", {"patch": "good"})]


@pytest.mark.parametrize("namespace, kind", [({"context": 3}, "int"), ({"context": None}, "NoneType"),
                                             ({}, "NoneType"), ({"context": ["notes"]}, "list")])
def test_finish_refuses_a_context_that_is_no_text_before_it_asks_the_parent(namespace, kind):
    parent = Parent()
    finish = worker.helpers(worker_context(), parent, role=worker.NOTEBOOK, namespace=namespace)["finish"]
    with pytest.raises(TypeError, match=f"`context` is {kind}, not str"):
        finish()
    assert parent.requests == []


def test_a_done_message_holds_the_context_its_cell_left_only_when_the_cell_changed_it():
    message: Dict[str, Any] = {"error": None}
    worker.synced_context({"context": "given"}, "given", message)
    assert message == {"error": None, "context": None}
    worker.synced_context({"context": "edited"}, "given", message)
    assert message == {"error": None, "context": "edited"}
    worker.synced_context({"context": ""}, "given", message)
    assert message == {"error": None, "context": ""}


def test_a_context_left_as_no_text_is_dropped_and_the_cell_s_error_says_so():
    message: Dict[str, Any] = {"error": None, "context": "stale"}
    worker.synced_context({"context": ["notes"]}, "given", message)
    assert message == {"error": "`context` was left as list, not str, so that edit was dropped", "context": None}
    message = {"error": "Traceback\nZeroDivisionError: division by zero"}
    worker.synced_context({}, "given", message)
    assert message == {"context": None, "error": "Traceback\nZeroDivisionError: division by zero\n"
                                                 "`context` was left as NoneType, not str, so that edit was dropped"}


def test_serve_sets_the_context_an_exec_message_holds_and_answers_with_what_its_cell_left():
    loop = Loopback([INIT, {"op": "exec", "code": "print(context)\ncontext += ' and more'", "context": "given"},
                     {"op": "exec", "code": "print(context)", "context": "given"},
                     {"op": "exec", "code": "context = 1", "context": "given"},
                     {"op": "exec", "code": "print(context)\ncontext = 'unsent'"},
                     {"op": "exec", "code": "print('finish' in globals(), 'submit' in globals())", "context": ""}])
    worker.serve(loop.recv, loop.send, cpu_seconds=None)
    cells = loop.sent[1:]
    assert [message["op"] for message in loop.sent] == ["ready", *["done"] * 5]
    assert [message.get("context", "absent") for message in cells] == ["given and more", None, None, "absent", None]
    assert [message["stdout_shown"] for message in cells] == ["given\n", "given\n", "", "1\n", "False True\n"]
    assert cells[2]["error"] == "`context` was left as int, not str, so that edit was dropped"
    assert [message["error"] for index, message in enumerate(cells) if index != 2] == [None] * 4


def test_serve_gives_a_session_told_the_notebook_s_role_finish_over_its_context():
    init = {**INIT, "role": worker.NOTEBOOK, "context": {**worker_context(), "sessions": [{"index": 0}, {"index": 1}]}}
    code = "print(len(sessions), 'submit' in globals())\ncontext = 'kept'\nfinish()\ncontext = 'not run'"
    loop = Loopback([init, {"op": "exec", "code": code, "context": "old"}],
                    reply=lambda message: {"op": "reply", "value": {"accepted": True, "message": "ok"}})
    worker.serve(loop.recv, loop.send, cpu_seconds=None)
    assert [message["op"] for message in loop.sent] == ["ready", "submit", "done"]
    assert loop.sent[1] == {"op": "submit", "patch": "kept"}
    kept = loop.sent[2]
    assert (kept["submitted"], kept["context"], kept["stdout_shown"], kept["error"]) == ("kept", "kept", "2 False\n",
                                                                                         None)


# The scheduler


def cells(transport, blocks: Dict[int, List[str]], contexts: Optional[Dict[int, str]] = None):
    return run_cells(transport, blocks, Asked(), cell_wall_seconds=20.0, step_deadline=time.monotonic() + 60.0,
                     shown_chars=200, stored_chars=2000, contexts=contexts)


@pytest.mark.parametrize("context, reason", [
    (3, "its context is int, not str"), (["notes"], "its context is list, not str"),
    ("x" * (MAX_TEXT_CHARS + 1), f"its context has {MAX_TEXT_CHARS + 1} characters, over {MAX_TEXT_CHARS}"),
])
def test_a_done_message_whose_context_is_no_text_or_too_long_kills_its_repl_alone(context, reason):
    assert malformed(done(context=context), shown_chars=200, stored_chars=2000) == reason
    transport = Scripted([[(0, done(context=context)), (1, done(context="kept"))]])
    contexts = {0: "zero", 1: "one"}
    ran = cells(transport, {0: ["1"], 1: ["2"]}, contexts)
    assert ran[0].ended == f"its REPL sent a malformed done message: {reason}" and transport.killed == [0]
    assert (ran[0].cap, ran[0].edits, ran[1].ended, ran[1].edits) == (REPL_ENDED, [], None, [(1, "kept")])
    assert contexts == {0: "zero", 1: "kept"}


def test_a_done_message_may_hold_a_context_of_text_none_or_no_context():
    for message in (done(), done(context=None), done(context=""), done(context="x" * MAX_TEXT_CHARS)):
        assert malformed(message, shown_chars=200, stored_chars=2000) is None
    assert malformed({**done(context="notes"), "error": 7}, shown_chars=200, stored_chars=2000) == (
        "its error is int, not str")
    assert malformed({**done(context="notes"), "timed_out": 0}, shown_chars=200, stored_chars=2000) == (
        "its timed_out is int, not bool")


def test_each_cell_is_sent_its_sample_s_context_and_the_one_it_leaves_replaces_it():
    transport = Scripted([[(0, done(context="edited")), (1, done(context=None))],
                          [(0, done())], [(0, done(context="again \ud800"))]])
    contexts = {0: "zero", 1: "one"}
    ran = cells(transport, {0: ["a", "b", "c"], 1: ["d"]}, contexts)
    assert transport.sent == [(0, {"op": "exec", "code": "a", "context": "zero"}),
                              (1, {"op": "exec", "code": "d", "context": "one"}),
                              (0, {"op": "exec", "code": "b", "context": "edited"}),
                              (0, {"op": "exec", "code": "c", "context": "edited"})]
    assert contexts == {0: "again \\ud800", 1: "one"}
    assert (ran[0].edits, ran[1].edits) == ([(1, "edited"), (3, "again \\ud800")], [])
    assert len(ran[0].results) == 3 and ran[0].ended is None


def test_without_contexts_no_cell_is_sent_one_and_one_a_repl_sends_is_not_taken():
    transport = Scripted([[(0, done(context="edited"))]])
    ran = cells(transport, {0: ["a"]})
    assert transport.sent == [(0, {"op": "exec", "code": "a"})]
    assert ran[0].edits == [] and len(ran[0].results) == 1 and ran[0].ended is None


def test_a_request_s_context_is_not_taken():
    transport = Scripted([[(0, {"op": "check", "patch": "p", "context": "forged"})], [(0, done())]])
    contexts = {0: "zero"}
    ran = cells(transport, {0: ["a"]}, contexts)
    assert contexts == {0: "zero"} and ran[0].edits == [] and len(ran[0].results) == 1


# The sessions


class Recording(ThreadTransport):
    """The thread fake, keeping the init messages it was started with."""

    def start(self, inits):
        self.inits = inits
        return super().start(inits)


class Unstarted(ThreadTransport):
    """The thread fake with no REPL that starts."""

    def start(self, inits):
        return {index: "its REPL could not start: no" for index in inits}


def sampler(model, transport=None, *, settings=SETTINGS, clm: Optional[CLMSettings] = CLM, gate=None, trace=None,
            kind: SessionKind = PATCH_SESSION, stream: str = "", clock=None) -> RLMSampler:
    return RLMSampler(model, settings, episode=1, base_seed=16,
                      gate=gate or (lambda patch: None if patch.startswith("<<<<<<< SEARCH") else "refused"),
                      transport=transport or ThreadTransport(), trace=trace or RLMTrace(None),
                      clock=clock or time.monotonic, clm=clm, kind=kind, stream=stream)


def user_prompts(model: ScriptedModel) -> List[str]:
    return [call["prompts"][0]["user_prompt"] for call in model.calls]


def written_by(run_: RLMSampler) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    run_.trace.write = found.append
    return found


def test_with_the_editable_context_off_a_session_s_prompts_and_messages_hold_no_context():
    model = ScriptedModel(by_turn({1: repl("context = 'mine'\nprint(context)"), 2: repl(f"submit({PATCH!r})")}))
    transport = Recording()
    run_ = sampler(model, transport, clm=None)
    written = written_by(run_)
    samples = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    first, second = user_prompts(model)
    assert first == "USER\n" + turn_header(1, SETTINGS)
    assert second == (first + "### Your answer\nPlan: compute, then patch.\n```repl\ncontext = 'mine'\nprint(context)"
                      "\n```\n### REPL output\n[block 1]\nmine\n" + turn_header(2, SETTINGS))
    assert run_.first_prompt == first_prompt(ROOT_HEADER, "USER\n", SETTINGS)
    assert transport.sent == [(0, {"op": "exec", "code": "context = 'mine'\nprint(context)\n"}),
                              (0, {"op": "exec", "code": f"submit({PATCH!r})\n"}),
                              (0, {"op": "reply", "value": {"accepted": True,
                                                            "message": "accepted: the trainer's checks pass"}})]
    assert set(transport.inits[0]) == {"op", "context", "seed", "shown_chars", "stored_chars"}
    assert (samples[0].patch, samples[0].context, samples[0].context_edits) == (PATCH, "", 0)
    assert {row["event"] for row in written} == {"call", "cell", "gate"}


def test_a_session_s_context_starts_as_its_prompt_and_each_turn_left_alone_is_appended_to_it():
    model = ScriptedModel(by_turn({1: repl("print(context.count('USER'), context.endswith('# Session\\n'))"),
                                   2: repl(f"submit({PATCH!r})")}))
    transport = Recording()
    run_ = sampler(model, transport)
    assert run_.first_prompt is None
    start = "USER\n# Session\n"
    samples = run_.run(1, ROOT_HEADER, start, CONTEXT)
    first, second = user_prompts(model)
    assert first == f"{start}## Turn 1 of 3\n{CODE_ONLY}\nContext: about {estimate(start)} of 4000 tokens.\n"
    assert run_.first_prompt == {"system_prompt": ROOT_HEADER, "user_prompt": first}
    turn = ("### Your answer\nPlan: compute, then patch.\n```repl\nprint(context.count('USER'), "
            "context.endswith('# Session\\n'))\n```\n### REPL output\n[block 1]\n1 True\n")
    assert second == (f"{first}{turn}## Turn 2 of 3\n{CODE_ONLY}\nContext: about {estimate(first + turn)} of 4000 "
                      "tokens.\n")
    # a cell is sent the context without its own turn's header, and an amender's worker is told no role
    assert [message["context"] for _, message in transport.sent if message["op"] == "exec"] == [start, first + turn]
    assert "role" not in transport.inits[0]
    assert samples[0].patch == PATCH and samples[0].context_edits == 0
    assert samples[0].context.startswith(first + turn) and samples[0].context == start + samples[0].transcript


def test_a_cell_s_assignment_to_context_changes_what_the_next_turn_s_prompt_holds():
    model = ScriptedModel(by_turn({1: repl("print('read')"), 2: repl("context = context.replace('USER', 'NOTES')"),
                                   3: repl(f"submit({PATCH!r})")}))
    samples = sampler(model).run(1, ROOT_HEADER, "USER evidence\n", CONTEXT)
    first, second, third = user_prompts(model)
    assert second.startswith(first + "### Your answer\n")
    before = second[:second.rindex("## Turn 2 of 3\n")]
    after, turn = third[:third.rindex("## Turn 2 of 3\n")], third[third.rindex("## Turn 2 of 3\n"):]
    assert "USER" in before and after == before.replace("USER", "NOTES") and after.startswith("NOTES evidence\n")
    # the turn that made the edit is appended to what it left
    assert turn.startswith(f"## Turn 2 of 3\n{CODE_ONLY}\nContext: about {estimate(before)} of 4000 tokens.\n"
                           "### Your answer\nPlan: compute, then patch.\n```repl\ncontext = context.replace('USER', "
                           "'NOTES')\n```\n### REPL output\n[block 1]\n(no output)\n## Turn 3 of 3: your last\n")
    assert turn.endswith(f"Context: about {estimate(third[:third.rindex('## Turn 3 of 3')])} of 4000 tokens.\n")
    assert (samples[0].patch, samples[0].context_edits) == (PATCH, 1)
    # the turns as they were stay in the session's transcript
    assert "USER" not in samples[0].context[:len(after)] and "print('read')" in samples[0].transcript


def test_a_rewritten_context_that_does_not_end_its_last_line_gets_a_newline_before_the_next_turn():
    model = ScriptedModel(by_turn({1: repl("context = 'my notes'"), 2: repl("context = ''"),
                                   3: repl("context = 'kept\\n'"), 4: repl(f"submit({PATCH!r})")}))
    samples = sampler(model, settings=dataclasses.replace(SETTINGS, max_root_turns=4)).run(1, ROOT_HEADER, "USER\n",
                                                                                          CONTEXT)
    _, second, third, fourth = user_prompts(model)
    assert second.startswith(f"my notes\n## Turn 1 of 4\n{CODE_ONLY}\nContext: about ")
    assert third.startswith(f"## Turn 2 of 4\n{CODE_ONLY}\nContext: about ")
    assert fourth.startswith(f"kept\n## Turn 3 of 4\n{CODE_ONLY}\nContext: about ")
    assert (samples[0].patch, samples[0].context_edits) == (PATCH, 3)


def test_the_blocks_of_one_turn_see_each_other_s_edits_and_each_edit_is_traced_after_its_cell(tmp_path):
    model = ScriptedModel(by_turn({1: repl("context = 'first'", "print(context)\ncontext += ' second'",
                                           "print(context)"),
                                   2: repl("context = context.replace('first', 'FIRST')\n" + f"submit({PATCH!r})")}))
    run_ = sampler(model, trace=RLMTrace(tmp_path / "t.jsonl"))
    samples = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    found = [row for row in rows(tmp_path / "t.jsonl") if row["event"] != "call"]
    assert [(row["event"], row["turn"], row.get("block")) for row in found] == [
        ("cell", 1, 1), ("context_edit", 1, 1), ("cell", 1, 2), ("context_edit", 1, 2), ("cell", 1, 3),
        ("gate", 2, None), ("cell", 2, 1), ("context_edit", 2, 1)]
    assert [row["stdout_shown"] for row in found if row["event"] == "cell"] == ["", "first\n", "first second\n", ""]
    edits = [row for row in found if row["event"] == "context_edit"]
    assert edits[:2] == [{"event": "context_edit", "sample": 0, "turn": 1, "block": 1, "chars": 5, "context": "first"},
                         {"event": "context_edit", "sample": 0, "turn": 1, "block": 2, "chars": 12,
                          "context": "first second"}]
    # the whole context the cell left: what turn 1 left, its turn appended, then turn 2's rewrite of it
    assert edits[2]["context"].startswith("FIRST second\n## Turn 1 of 3\n") and edits[2]["chars"] == len(
        edits[2]["context"])
    assert (samples[0].patch, samples[0].context_edits, samples[0].cells) == (PATCH, 3, 4)
    assert samples[0].context.startswith(edits[2]["context"] + "## Turn 2 of 3\n")
    # the root prompt after an edit no longer extends the one before, and is written whole
    calls = [row for row in rows(tmp_path / "t.jsonl") if row["event"] == "call"]
    assert "user_prompt" in calls[1] and calls[1]["user_prompt"].startswith("first second\n## Turn 1 of 3\n")


def test_a_context_left_as_no_text_is_dropped_with_a_note_in_the_cell_s_error_and_the_context_kept():
    model = ScriptedModel(by_turn({1: repl("context = 3", "print(context)", "context = None\n1 / 0", "del context"),
                                   2: repl(f"submit({PATCH!r})")}))
    transport = ThreadTransport()
    run_ = sampler(model, transport)
    written = written_by(run_)
    samples = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    first, second = user_prompts(model)
    errors = [row["error"] for row in written if row["event"] == "cell"]
    assert errors[0] == "`context` was left as int, not str, so that edit was dropped" and errors[1] is None
    assert "ZeroDivisionError: division by zero\n" in errors[2] and errors[2].endswith(
        "`context` was left as NoneType, not str, so that edit was dropped")
    assert errors[3] == "`context` was left as NoneType, not str, so that edit was dropped"
    assert second.startswith(first + "### Your answer\n") and (
        "[block 1]\n`context` was left as int, not str, so that edit was dropped\n[block 2]\nUSER\n\n[block 3]\n"
        "Traceback") in second
    assert [message["context"] for _, message in transport.sent if message["op"] == "exec"][:4] == ["USER\n"] * 4
    assert (samples[0].patch, samples[0].context_edits) == (PATCH, 0)
    assert not [row for row in written if row["event"] == "context_edit"]


def test_with_a_tokenizer_the_header_states_the_context_s_size_exactly_and_reminds_near_its_budget():
    model = ScriptedModel(by_turn({1: repl("context = chr(126) * 901"), 2: repl("print(len(context))"),
                                   3: repl(f"submit({PATCH!r})")}), sizes=tildes)
    run_ = sampler(model, clm=TIGHT)
    samples = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    first, second, third = user_prompts(model)
    assert first == f"USER\n## Turn 1 of 3\n{CODE_ONLY}\nContext: 0 of 1000 tokens.\n"
    assert second.endswith(f"## Turn 2 of 3\n{CODE_ONLY}\nContext: 901 of 1000 tokens{NEAR}")
    # a session near its budget, turn after turn, goes on
    assert third.endswith(f"{turn_header(3, SETTINGS)}Context: 901 of 1000 tokens{NEAR}")
    assert samples[0].patch == PATCH and run_.caps_fired == []


def test_a_turn_asked_again_is_told_its_context_s_size_and_is_not_the_turn_after_the_one_told_to_shorten_it():
    def answer(prompt: Dict[str, str], seed: int):
        user = prompt["user_prompt"]
        turn = turn_of(user)
        if turn == 1:
            return outcome(repl("context = chr(126) * 4100"))
        if turn == 2:
            return outcome(repl("context = 'short'") if "## Turn 2 of 3, asked again" in user else "I will shorten it.")
        return outcome(repl(f"submit({PATCH!r})"))

    model = ScriptedModel(answer)
    run_ = sampler(model, clm=TIGHT)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    told, again, last = user_prompts(model)[1:]
    assert told.endswith(f"## Turn 2 of 3\n{CODE_ONLY}\nContext: about {estimate(told[:told.rindex('## Turn 2')])} of "
                         f"1000 tokens{OVER}")
    # none of the answer's code ran, so the session could not have shortened its context: it is asked again, not ended
    held = again[:again.rindex("## Turn 2 of 3, asked again")]
    assert held.endswith("[this answer is not counted as a turn]\n")
    assert again.endswith(f"## Turn 2 of 3, asked again\n{ASKED_AGAIN}\nContext: about {estimate(held)} of 1000 "
                          f"tokens{OVER}")
    assert last.startswith("short\n## Turn 2 of 3, asked again") and "of 1000 tokens.\n" in last
    assert (state.patch, state.asked_again, state.over_budget, run_.caps_fired) == (PATCH, 1, False, [])


def test_a_turn_first_told_to_shorten_its_context_when_asked_again_is_the_turn_told_to():
    def answer(prompt: Dict[str, str], seed: int):
        again = "## Turn 1 of 3, asked again" in prompt["user_prompt"]
        return outcome(repl("print(1)") if again else chr(126) * 4100)

    model = ScriptedModel(answer)
    run_ = sampler(model, clm=TIGHT)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    first, again = user_prompts(model)
    # the turn's first answer put the context over its budget: its code, asked for again, left it there
    assert "of 1000 tokens.\n" in first and again.endswith(f"tokens{OVER}")
    assert (state.turns, state.cells, state.cap, run_.caps_fired) == (1, 1, CONTEXT_BUDGET, [CONTEXT_BUDGET])


def test_a_notebook_s_session_keeps_no_checked_draft_to_hand_in_and_a_patch_session_does():
    notebook, patching = (sampler(ScriptedModel(lambda prompt, seed: outcome("")), kind=kind)
                          for kind in (NOTEBOOK_SESSION, PATCH_SESSION))
    for run_ in (notebook, patching):
        run_.samples = {0: Sample(0)}
        assert run_.gate(0, "check", PATCH)["accepted"]
    assert (notebook.samples[0].checked, patching.samples[0].checked) == (None, PATCH)


@pytest.mark.parametrize("sizes", [None, tildes])
def test_a_session_over_its_budget_two_turns_running_ends_and_one_that_shortens_its_context_goes_on(sizes):
    def answer(prompt: Dict[str, str], seed: int):
        turn = turn_of(prompt["user_prompt"])
        if turn == 1:
            return outcome(repl("context = chr(126) * 4100"))
        if seed == call_seed(16, 1, 0, "root", turn - 1):
            return outcome(repl("print(len(context))"))
        return outcome(repl("context = 'short'") if turn == 2 else repl(f"submit({PATCH!r})"))

    model = ScriptedModel(answer, sizes=sizes)
    run_ = sampler(model, clm=TIGHT, settings=dataclasses.replace(SETTINGS, max_root_turns=4))
    written = written_by(run_)
    samples = run_.run(2, ROOT_HEADER, "USER\n", CONTEXT)

    def count(context: str) -> str:
        return f"about {estimate(context)}" if sizes is None else str(context.count("~"))

    assert [len(call["prompts"]) for call in model.calls] == [2, 2, 1]
    warned = model.calls[1]["prompts"][0]["user_prompt"]
    told = count(warned[:warned.rindex("## Turn 2 of 4\n")])
    assert warned.endswith(f"## Turn 2 of 4\n{CODE_ONLY}\nContext: {told} of 1000 tokens{OVER}")
    assert model.calls[1]["prompts"][1]["user_prompt"] == warned
    assert samples[0].unfinished == (f"ended because its context has {count(samples[0].context)} tokens at turn 3, "
                                     "over its budget of 1000, after a turn told to shorten it")
    assert (samples[0].cap, samples[0].turns, samples[0].patch) == (CONTEXT_BUDGET, 2, None)
    assert run_.caps_fired == [CONTEXT_BUDGET] == ["clm_context_max_tokens"]
    assert samples[0].record()["outcome"] == "unfinished" and samples[0].over_budget
    # the session that shortened its context in the turn told to is counted again, and goes on
    last = model.calls[2]["prompts"][0]["user_prompt"]
    assert last.startswith("short\n## Turn 2 of 4\n") and last.endswith(
        f"## Turn 3 of 4\n{CODE_ONLY}\nContext: {count(last[:last.rindex('## Turn 3 of 4')])} of 1000 tokens.\n")
    assert (samples[1].patch, samples[1].unfinished, samples[1].over_budget) == (PATCH, None, False)
    assert [(row["sample"], row["turn"]) for row in written if row["event"] == "call"] == [
        (0, 1), (1, 1), (0, 2), (1, 2), (1, 3)]
    assert [turn["sessions"] for turn in run_.turns] == [2, 2, 2]


def test_a_session_over_its_budget_again_after_a_turn_within_it_is_told_again_not_ended():
    model = ScriptedModel(by_turn({1: repl("context = chr(126) * 1001"), 2: repl("context = 'short'"),
                                   3: repl("context = chr(126) * 1001"), 4: repl("context = 'short'"),
                                   5: repl(f"submit({PATCH!r})")}), sizes=tildes)
    run_ = sampler(model, clm=TIGHT, settings=dataclasses.replace(SETTINGS, max_root_turns=5))
    samples = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    lines = [prompt.splitlines()[-1] for prompt in user_prompts(model)]
    assert lines == ["Context: 0 of 1000 tokens.", f"Context: 1001 of 1000 tokens{OVER}".rstrip("\n"),
                     "Context: 0 of 1000 tokens.", f"Context: 1001 of 1000 tokens{OVER}".rstrip("\n"),
                     "Context: 0 of 1000 tokens."]
    assert samples[0].patch == PATCH and run_.caps_fired == []


def test_a_session_s_calls_draw_their_seeds_from_its_sampler_s_stream():
    script = {1: repl("print(llm_query('q'))"), 2: repl(f"submit({PATCH!r})")}
    seeds = {}
    for stream in ("", "notebook-"):
        model, transport = ScriptedModel(by_turn(script)), Recording()
        sampler(model, transport, stream=stream).run(1, ROOT_HEADER, "USER\n", CONTEXT)
        seeds[stream] = [call["seeds"][0] for call in model.calls] + [transport.inits[0]["seed"]]
    assert seeds[""] == [call_seed(16, 1, 0, "root", 0), call_seed(16, 1, 0, "sub", 0), call_seed(16, 1, 0, "root", 1),
                         call_seed(16, 1, 0, "repl", 0)]
    assert seeds["notebook-"] == [call_seed(16, 1, 0, "notebook-root", 0), call_seed(16, 1, 0, "notebook-sub", 0),
                                  call_seed(16, 1, 0, "notebook-root", 1), call_seed(16, 1, 0, "notebook-repl", 0)]
    assert not set(seeds[""]) & set(seeds["notebook-"])


def test_a_notebook_s_session_keeps_the_context_as_it_stands_when_finish_is_called():
    swallowed = ("context = 'KEEP this'\ntry:\n    finish()\nexcept BaseException:\n    context = 'later'\n"
                 "print(finish())")
    model = ScriptedModel(by_turn({1: repl("print('finish' in globals(), 'submit' in globals(), len(sessions))\n"
                                           "context = 'vague'\nprint(finish())"),
                                   2: repl(swallowed, "print('not run')")}))
    transport = Recording()
    run_ = sampler(model, transport, kind=NOTEBOOK_SESSION, stream="notebook-",
                   gate=lambda notebook: None if notebook.startswith("KEEP") else "it keeps nothing")
    written = written_by(run_)
    samples = run_.run(1, NOTEBOOK_HEADER, "NOTEBOOK\n", {**CONTEXT, "sessions": [{"index": 0}]})
    assert transport.inits[0]["role"] == "notebook"
    shown = [row["stdout_shown"] for row in written if row["event"] == "cell"]
    assert shown == ["True False 1\nfinish refused: it keeps nothing\nFalse\n",
                     "finish refused: this session already ended with its accepted patch; nothing more is taken\n"
                     "False\n"]
    assert [(row["op"], row["patch"], row["accepted"]) for row in written if row["event"] == "gate"] == [
        ("submit", "vague", False), ("submit", "KEEP this", True), ("submit", "later", False)]
    assert (samples[0].patch, samples[0].unfinished, samples[0].cells, samples[0].turns) == ("KEEP this", None, 2, 2)
    # a refused notebook is the context its cell left, so the next turn starts from it
    assert user_prompts(model)[1].startswith("vague\n## Turn 1 of 3\n")


def test_a_notebook_s_session_out_of_turns_is_asked_for_the_notebook_in_its_last_and_ends_without_one():
    model = ScriptedModel(by_turn({1: repl("print(1)"), 2: repl("context = 5\nfinish()"),
                                   3: repl("context = 'thoughts'")}))
    run_ = sampler(model, kind=NOTEBOOK_SESSION, stream="notebook-")
    written = written_by(run_)
    samples = run_.run(1, NOTEBOOK_HEADER, "NOTEBOOK\n", {**CONTEXT, "sessions": []})
    header, size = user_prompts(model)[2].rsplit("Context: about ", 1)
    assert header.endswith(f"## Turn 3 of 3: your last\n{NOTEBOOK_SESSION.last_turn} {CODE_ONLY}\n")
    assert size.endswith(" of 4000 tokens.\n")
    assert (samples[0].patch, samples[0].unfinished, samples[0].cap) == (
        None, "used its 3 turns without a kept notebook", "turns")
    assert run_.caps_fired == ["turns"] and not [row for row in written if row["event"] == "gate"]
    error = [row["error"] for row in written if row["event"] == "cell"][1]
    assert "TypeError: `context` is int, not str\n" in error and error.endswith(
        "`context` was left as int, not str, so that edit was dropped")


def test_a_sampler_none_of_whose_repls_start_sends_no_prompt():
    model = ScriptedModel(by_turn({}))
    run_ = sampler(model, Unstarted())
    samples = run_.run(2, ROOT_HEADER, "USER\n", CONTEXT)
    assert run_.first_prompt is None and model.calls == []
    assert [state.unfinished for state in samples] == ["ended because its REPL could not start: no"] * 2
    assert [state.context for state in samples] == ["USER\n"] * 2


def test_replaying_the_recorded_outputs_reproduces_every_context_and_patch(tmp_path):
    def answer(prompt, seed):
        if not is_root(prompt):
            return outcome(f"answer {seed % 7}")
        turn = turn_of(prompt["user_prompt"])
        return outcome(repl("import random\ncontext += f'draw {random.random()} of {sorted(set(\"abc\"))}: '\n"
                            "context += llm_query('q')") if turn == 1 else
                       repl(f"context = context.upper()\nsubmit({PATCH!r} if random.random() < 2 else '')"))

    # worker processes: each REPL's random and hash seed are its own (the thread fake's threads share one module)
    first = sampler(ScriptedModel(answer), PlainProcessTransport(SandboxLimits(5, 60)),
                    trace=RLMTrace(tmp_path / "a.jsonl")).run(3, ROOT_HEADER, "U\n", CONTEXT)
    again = sampler(RecordedModel(tmp_path / "a.jsonl"), PlainProcessTransport(SandboxLimits(5, 60)),
                    trace=RLMTrace(tmp_path / "b.jsonl")).run(3, ROOT_HEADER, "U\n", CONTEXT)
    assert [state.patch for state in again] == [state.patch for state in first] == [PATCH] * 3
    assert [state.context for state in again] == [state.context for state in first]
    assert strip_timings(rows(tmp_path / "a.jsonl")) == strip_timings(rows(tmp_path / "b.jsonl"))
    edits = [row["context"] for row in rows(tmp_path / "a.jsonl") if row["event"] == "context_edit"]
    assert len(edits) == 6 and len(set(edits[:3])) == 3 and all(edit.startswith("U\ndraw 0.") for edit in edits[:3])
    assert [state.context_edits for state in first] == [2, 2, 2] and all(
        state.context.startswith("U\nDRAW 0.") for state in first)


# The amender


def scripted(answer: Callable[[str, str], str]) -> ValidatedJudge:
    return ValidatedJudge(ScriptedJudge(answer), num_tries=1, max_retry_seconds=None)


def by_root_turn(script: Dict[int, str]) -> ValidatedJudge:
    """A judge answering a session's root turn t with `script[t]`."""
    return scripted(lambda system_prompt, user_prompt: script[turn_of(user_prompt)])


def clm_run(out: Path, **amender: Any):
    return run(out, agent_script=RLMScript(sessions=2), rlm=True, rlm_max_root_turns=3, clm=True, **amender)


@pytest.fixture(scope="module")
def clm_out(tmp_path_factory):
    """A scripted run with the editable context on; the tests that take it read it only."""
    out = tmp_path_factory.mktemp("clm") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
        patch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
        clm_run(out)
    return out


def amender(out: Path, episode: int, backend: Optional[ValidatedJudge] = None, **settings: Any):
    """The run's REPL amender as episode `episode` began, `settings` set over the run's, and the ruleset it revises."""
    def build(task_spec, ra_cfg, backend, *, weights):
        return RLMRuleAmendment(task_spec, OmegaConf.create({**OmegaConf.to_container(ra_cfg), **settings}), backend,
                                weights=weights)

    return amender_at(out, episode, build_task_spec(run_config(out)), FEEDBACK, amender=build, backend=backend)


def updating(out: Path, tmp_path: Path, backend: ValidatedJudge, **settings: Any) -> Tuple[RLMRuleAmendment, Path]:
    """The run's amender after episode 1's scoring, with a notebook and sessions of the test's, and the prior trace's
    path in a copy of the episode's directory, which its notebook's session reads and writes."""
    ra_dir = tmp_path / "rule_amendment"
    shutil.copytree(out / "episode_1" / "rule_amendment", ra_dir)
    for name in (PRIOR_TRACE_FNAME, NOTEBOOK_TRACE_FNAME, PRIOR_FNAME):
        (ra_dir / name).unlink()
    agent, _ = amender(out, 2, backend, **settings)
    agent.prior = "OLD NOTEBOOK"
    agent.sessions = [{"index": 0, "outcome": "unfinished", "context": "SESSION 0"},
                      {"index": 1, "outcome": "submitted", "context": "SESSION 1"}]
    return agent, ra_dir / PRIOR_TRACE_FNAME


def test_the_notebook_s_session_is_told_of_a_session_that_handed_in_its_checked_patch_as_handed_in(clm_out,
                                                                                                    fake_sandbox):
    agent, _ = amender(clm_out, 2, scripted(RLMScript(sessions=2)))
    agent.note_session(0, Sample(0, context="kept", patch=PATCH, handed_in="used its 3 turns"))
    assert agent.sessions == [{"index": 0, "outcome": "handed_in", "context": "kept"}]
    assert '"handed_in": it ended before answering' in notebook_system_prompt(FEEDBACK, SETTINGS, CLM, "ENVIRONMENT")


def test_a_step_s_trace_row_records_the_budgets_and_each_session_s_edits_and_context_size(clm_out, tmp_path,
                                                                                          fake_sandbox):
    agent, previous = amender(clm_out, 2, scripted(RLMScript(sessions=2)), clm_reminder_tokens=1024)
    notebook = f"{NOTEBOOK} 1: sessions unfinished, submitted"
    assert agent.prior == notebook and agent.sessions == []
    patches = agent.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    row = rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)[0]
    assert row["result"] == patches and row["rlm"]["trace"] == RLM_TRACE_FNAME
    assert row["rlm"]["clm"] == {
        "settings": {"context_max_tokens": 32768, "reminder_tokens": 1024, "notebook_max_tokens": 8192,
                     "notebook_max_root_turns": 4},
        "samples": [{"index": index, "context_edits": 1, "context_chars": len(agent.sessions[index]["context"])}
                    for index in range(2)]}
    assert [(session["index"], session["outcome"]) for session in agent.sessions] == [(0, "unfinished"),
                                                                                      (1, "submitted")]
    start = f"# Notebook\n{notebook}\n\n# Episode 2\n## Rule Set You Revise\nMeta-Rule 1: "
    assert all(session["context"].startswith(start) and f"# Session\n{NOTE}\n## Turn 1 of 3\n" in session["context"]
               and set(session) == {"index", "outcome", "context"} for session in agent.sessions)
    # the row's prompt is the first root prompt as sent, its context's size stated
    system_prompt, user_prompt, _ = agent.root_prompt(previous)
    assert user_prompt.startswith(start) and user_prompt.endswith("- `intent_rubric`: 5 score levels\n\n# Session\n")
    assert row["prompt"] == {"system_prompt": system_prompt, "user_prompt": (
        f"{user_prompt}## Turn 1 of 3\n{CODE_ONLY}\nContext: about {estimate(user_prompt, system_prompt)} of 32768 "
        "tokens.\n")}
    assert "# Your Context\n" in system_prompt


def test_with_the_editable_context_off_a_step_records_and_keeps_nothing_of_it(clm_out, tmp_path, fake_sandbox):
    agent, previous = amender(clm_out, 2, scripted(RLMScript(sessions=2)), clm=False)
    assert agent.clm is None
    agent.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    row = rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)[0]
    system_prompt, user_prompt, _ = agent.root_prompt(previous)
    assert "clm" not in row["rlm"] and agent.sessions == []
    assert row["prompt"] == first_prompt(system_prompt, user_prompt, agent.settings)
    assert user_prompt.startswith("# Previous Rule Set\n") and "# Your Context" not in system_prompt
    assert not [found for found in rows(tmp_path / RLM_TRACE_FNAME) if found["event"] == "context_edit"]


def test_with_the_editable_context_off_the_prior_update_is_the_plain_amender_s(clm_out, tmp_path, fake_sandbox):
    script = RLMScript(sessions=2)
    agent, _ = amender(clm_out, 2, scripted(script), clm=False)
    assert agent.posterior_update(trace_path=tmp_path / PRIOR_TRACE_FNAME) == agent.prior == (
        "Rule amendment posterior 0")
    row = rows(tmp_path / PRIOR_TRACE_FNAME)[0]
    assert row["call"] == "posterior_update" and not {"kept", "rlm"} & set(row)
    assert not (tmp_path / NOTEBOOK_TRACE_FNAME).exists() and dict(script.counts) == {"ra_update": 1}
    assert agent.posterior_update() == "Rule amendment posterior 1"


def test_the_notebook_s_session_needs_the_trace_path_of_the_episode_it_reads(clm_out, fake_sandbox):
    agent, _ = amender(clm_out, 2, by_root_turn({}))
    with pytest.raises(ValueError, match="reads the episode's candidates from the directory of its trace: pass "
                                         "trace_path"):
        agent.posterior_update()
    assert agent.backend.judge.requests == []


def test_the_notebook_s_session_reads_the_episode_and_the_notebook_it_finishes_with_replaces_the_prior(
        clm_out, tmp_path, fake_sandbox):
    backend = by_root_turn({
        1: repl("print([(row['index'], row['outcome'], row['context']) for row in sessions])\n"
                "print(sorted(rules) == sorted(history[-1]['ruleset']), [row['chosen'] for row in candidates])\n"
                "print(context.startswith('# Notebook\\nOLD NOTEBOOK\\n'), 'submit' in globals())"),
        2: repl("context = 'Rule 2 is read yes most often.'\nfinish()")})
    agent, trace_path = updating(clm_out, tmp_path, backend)
    assert agent.posterior_update(trace_path=trace_path) == agent.prior == "Rule 2 is read yes most often."
    [row] = rows(trace_path)
    assert set(row) == {"call", "prompt", "prompt_tokens", "prompt_token_limit", "result", "kept", "unfinished", "rlm"}
    assert (row["call"], row["result"], row["kept"], row["unfinished"]) == (
        "posterior_update", ["Rule 2 is read yes most often."], True, {})
    system_prompt, user_prompt = row["prompt"]["system_prompt"], row["prompt"]["user_prompt"]
    assert system_prompt.startswith(NOTEBOOK_HEADER) and "You have 4 turns and 40 minutes" in system_prompt
    assert user_prompt.startswith("# Notebook\nOLD NOTEBOOK\n\n# Episode 1\n## Rule Set the Next Episode Revises\n"
                                  "Meta-Rule 1: ")
    assert user_prompt.count("\nTrajectory ") == 2 and "\n## Candidates of This Episode\nCandidate 0: not scored: " in (
        user_prompt)
    context = user_prompt[:user_prompt.rindex("## Turn 1 of 4\n")]
    assert context.endswith("- `sessions`: 2 sessions\n\n# Session\n") and user_prompt == (
        f"{context}## Turn 1 of 4\n{CODE_ONLY}\nContext: about {estimate(context, system_prompt)} of 32768 tokens.\n")
    assert (row["rlm"]["trace"], row["rlm"]["episode"], row["rlm"]["caps_fired"]) == (NOTEBOOK_TRACE_FNAME, 1, [])
    assert row["rlm"]["settings"]["max_root_turns"] == 4 and agent.settings.max_root_turns == 3
    assert [sample["outcome"] for sample in row["rlm"]["samples"]] == ["submitted"]
    assert row["rlm"]["clm"]["settings"] == CLMSettings().record()
    assert [(sample["index"], sample["context_edits"]) for sample in row["rlm"]["clm"]["samples"]] == [(0, 1)]
    trace = rows(trace_path.with_name(NOTEBOOK_TRACE_FNAME))
    assert [(found["event"], found.get("kind")) for found in trace] == [
        ("call", "root"), ("cell", None), ("call", "root"), ("gate", None), ("cell", None), ("context_edit", None)]
    assert trace[1]["stdout_shown"] == ("[(0, 'unfinished', 'SESSION 0'), (1, 'submitted', 'SESSION 1')]\n"
                                        "True [False, True, False]\nTrue False\n")
    assert [found["seed"] for found in trace if found["event"] == "call"] == [
        call_seed(16, 1, 0, "notebook-root", turn) for turn in range(2)]
    assert trace[-1]["context"] == "Rule 2 is read yes most often."


@pytest.mark.parametrize("tokenizer", [False, True])
def test_a_refused_notebook_prints_why_and_its_session_goes_on(clm_out, tmp_path, fake_sandbox, monkeypatch,
                                                               tokenizer):
    over = 1001 if tokenizer else 4001
    backend = by_root_turn({1: repl("context = '  \\n'\nprint(finish())"),
                            2: repl(f"context = 'x' * {over}\nprint(finish())", "context = 5\nfinish()"),
                            3: repl("context = 'short enough'\nfinish()")})
    if tokenizer:
        monkeypatch.setattr(backend, "prompt_size", lambda prompt: (len(prompt["user_prompt"]), 1 << 20))
    agent, trace_path = updating(clm_out, tmp_path, backend, clm_notebook_max_tokens=1000)
    assert agent.posterior_update(trace_path=trace_path) == "short enough"
    [row] = rows(trace_path)
    trace = rows(trace_path.with_name(NOTEBOOK_TRACE_FNAME))
    shown = [found for found in trace if found["event"] == "cell"]
    told = "1001" if tokenizer else "about 1001"
    assert [found["stdout_shown"] for found in shown[:2]] == [
        "finish refused: the notebook is empty\nFalse\n",
        f"finish refused: the notebook has {told} tokens; it may hold at most 1000: set `context` to a shorter one\n"
        "False\n"]
    assert "TypeError: `context` is int, not str\n" in shown[2]["error"]
    assert [(found["patch"], found["accepted"]) for found in trace if found["event"] == "gate"] == [
        ("  \n", False), ("x" * over, False), ("short enough", True)]
    assert (row["result"], row["kept"], row["rlm"]["samples"][0]["turns"]) == (["short enough"], True, 3)
    user_prompt = row["prompt"]["user_prompt"]
    context = user_prompt[:user_prompt.rindex("## Turn 1 of 4\n")]
    if tokenizer:
        assert user_prompt.endswith(f"Context: {len(context)} of 32768 tokens.\n")
        assert (row["prompt_tokens"], row["prompt_token_limit"]) == (len(user_prompt), 1 << 20)
    else:
        assert user_prompt.endswith(f"Context: about {estimate(context, row['prompt']['system_prompt'])} of 32768 "
                                    "tokens.\n")
        assert (row["prompt_tokens"], row["prompt_token_limit"]) == (None, None)


def test_the_notebook_must_hold_text_within_its_budget_counted_by_the_tokenizer_or_estimated(clm_out, fake_sandbox,
                                                                                            monkeypatch):
    agent, _ = amender(clm_out, 2, by_root_turn({}), clm_notebook_max_tokens=1000)
    gate = agent.notebook_gate()
    assert gate("") == gate(" \n\t") == "the notebook is empty"
    assert gate("x" * 4000) is None and gate("x") is None
    assert gate("x" * 4001) == ("the notebook has about 1001 tokens; it may hold at most 1000: set `context` to a "
                                "shorter one")
    monkeypatch.setattr(agent.backend, "prompt_size", lambda prompt: (len(prompt["user_prompt"].split()), 262144))
    assert gate("word " * 1000) is None
    assert gate("word " * 1001) == ("the notebook has 1001 tokens; it may hold at most 1000: set `context` to a "
                                    "shorter one")


def test_a_notebook_s_session_out_of_turns_leaves_the_notebook_as_it_was(clm_out, tmp_path, fake_sandbox, caplog):
    backend = by_root_turn({1: repl("print(len(sessions))"), 2: repl("context = 'unfinished thoughts'")})
    agent, trace_path = updating(clm_out, tmp_path, backend, clm_notebook_max_root_turns=2)
    assert agent.posterior_update(trace_path=trace_path) == agent.prior == "OLD NOTEBOOK"
    [row] = rows(trace_path)
    reason = "used its 2 turns without a kept notebook"
    assert (row["result"], row["kept"], row["unfinished"]) == (["OLD NOTEBOOK"], False, {"0": reason})
    assert row["rlm"]["caps_fired"] == ["turns"] and row["rlm"]["settings"]["max_root_turns"] == 2
    assert [(sample["outcome"], sample["reason"]) for sample in row["rlm"]["samples"]] == [("unfinished", reason)]
    assert f"The notebook's session {reason}; keeping the notebook as it was" in caplog.text
    last = backend.judge.requests[-1]
    assert "You have 2 turns and 40 minutes" in last["system_prompt"] and (
        "## Turn 2 of 2: your last\nSet `context` to the notebook you keep and call `finish()` in this turn's code"
        in last["user_prompt"])
    assert len(backend.judge.requests) == 2


def test_a_notebook_s_session_whose_repl_does_not_start_leaves_the_notebook_as_it_was(clm_out, tmp_path, monkeypatch,
                                                                                     fake_sandbox):
    backend = by_root_turn({})
    agent, trace_path = updating(clm_out, tmp_path, backend)
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: Unstarted())
    assert agent.posterior_update(trace_path=trace_path) == "OLD NOTEBOOK" and backend.judge.requests == []
    [row] = rows(trace_path)
    assert (row["kept"], row["unfinished"]) == (False, {"0": "ended because its REPL could not start: no"})
    # no prompt was sent: the row holds the session's first prompt as it would start, its context's size not stated
    assert row["prompt"]["user_prompt"].endswith(
        f"- `sessions`: 2 sessions\n\n# Session\n## Turn 1 of 4\n{CODE_ONLY}\n")
    assert rows(trace_path.with_name(NOTEBOOK_TRACE_FNAME)) == []


def test_a_step_none_of_whose_repls_start_records_the_first_prompt_as_it_would_start(clm_out, tmp_path, monkeypatch):
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: Unstarted())
    agent, previous = amender(clm_out, 2, by_root_turn({}))
    with pytest.raises(ValueError, match="No output from posterior_sampling"):
        agent.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    row = rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)[0]
    assert row["prompt"]["user_prompt"].endswith(f"# Session\n## Turn 1 of 3\n{CODE_ONLY}\n")
    assert row["unfinished"] == {str(index): "ended because its REPL could not start: no" for index in range(2)}
    # each session's context is as it started
    assert [session["context"] + f"## Turn 1 of 3\n{CODE_ONLY}\n" for session in agent.sessions] == [
        row["prompt"]["user_prompt"]] * 2
    assert [sample["context_edits"] for sample in row["rlm"]["clm"]["samples"]] == [0, 0]


# A scripted run with the editable context


def test_a_run_with_the_editable_context_carries_a_notebook_from_each_episode_to_the_next(tmp_path, fake_sandbox):
    out = tmp_path / "run"
    _, agent_ = clm_run(out)
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text())["config"]["rule_amendment"]
    assert record["clm"] is True and {key: record[key] for key in CLM_KEYS} == {
        key: getattr(RAConfig(), key) for key in CLM_KEYS}
    # the notebook starts as the task's prior
    notebook = build_task_spec(run_config(out)).get_ra_prior(FEEDBACK)
    assert json.loads((out / "episode_0" / "rule_amendment" / PRIOR_FNAME).read_text()) == {"prior": notebook}
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        sampling = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]
        assert sampling["prompt"]["system_prompt"].startswith(ROOT_HEADER)
        assert sampling["prompt"]["user_prompt"].startswith(
            f"# Notebook\n{notebook}\n\n# Episode {episode}\n## Rule Set You Revise\n")
        assert sampling["unfinished"] == {"0": "used its 3 turns without an accepted patch"}
        assert [(sample["index"], sample["context_edits"]) for sample in sampling["rlm"]["clm"]["samples"]] == [
            (0, 1), (1, 1)]
        sampled = [row for row in rows(ra_dir / RLM_TRACE_FNAME) if row["event"] == "call"]
        assert all(row["seed"] == call_seed(16, episode, row["sample"], row["kind"], row["k"]) for row in sampled)
        update = rows(ra_dir / PRIOR_TRACE_FNAME)[0]
        assert update["prompt"]["system_prompt"].startswith(NOTEBOOK_HEADER)
        assert update["prompt"]["user_prompt"].startswith(
            f"# Notebook\n{notebook}\n\n# Episode {episode}\n## Rule Set the Next Episode Revises\n")
        # the session's notebook replaces the one before it, for the next episode
        notebook = f"{NOTEBOOK} {episode}: sessions unfinished, submitted"
        assert json.loads((ra_dir / PRIOR_FNAME).read_text()) == {"prior": notebook}
        assert (update["call"], update["result"], update["kept"], update["unfinished"]) == (
            "posterior_update", [notebook], True, {})
        assert update["rlm"]["trace"] == NOTEBOOK_TRACE_FNAME == "notebook_rlm_trace.jsonl"
        trace = rows(ra_dir / NOTEBOOK_TRACE_FNAME)
        # `sessions` holds each session's outcome and the context it left, its note included
        assert next(row for row in trace if row["event"] == "cell")["stdout_shown"] == (
            "[(0, 'unfinished', True), (1, 'submitted', True)]\n")
        assert [(row["op"], row["patch"], row["accepted"]) for row in trace if row["event"] == "gate"] == [
            ("submit", notebook, True)]
        # the notebook's session draws its seeds from a stream of its own
        seeds = [row["seed"] for row in trace if row["event"] == "call"]
        assert seeds == [call_seed(16, episode, 0, "notebook-root", turn) for turn in range(2)]
        assert call_seed(16, episode, 0, "root", 0) in {row["seed"] for row in sampled}
        assert not set(seeds) & {row["seed"] for row in sampled}
    kinds = {RLMScript.kind(request["system_prompt"]) for request in agent_.requests}
    assert {"rlm_root", "rlm_sub", "rlm_notebook", "sg_sample"} <= kinds
    assert not {"ra_sample", "ra_update", "unexpected"} & kinds


def test_a_run_with_the_editable_context_is_rebuilt_the_same(tmp_path, fake_sandbox):
    out = tmp_path / "run"
    written = []
    # in the one directory: the notebook's session reads why a candidate was not scored, which names its patch file
    for _ in range(2):
        clm_run(out)
        written.append({path.relative_to(out).as_posix(): strip_timings(rows(path))
                        for path in sorted(out.glob("episode_*/rule_amendment/*.jsonl"))
                        if path.name.endswith("trace.jsonl") or path.name == PRIOR_FNAME})
        shutil.rmtree(out)
    assert written[0] == written[1] and len(written[0]) == 11


def test_replaying_a_run_s_recorded_outputs_reproduces_every_context_patch_and_notebook(clm_out, tmp_path, monkeypatch,
                                                                                       fake_sandbox):
    ra_dir = clm_out / "episode_2" / "rule_amendment"
    unasked = scripted(lambda system_prompt, user_prompt: "")
    agent, previous = amender(clm_out, 2, unasked)
    monkeypatch.setattr(rlm_session, "JudgeModel", lambda backend: RecordedModel(ra_dir / RLM_TRACE_FNAME))
    patches = agent.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    sampling = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert patches == sampling[0]["result"] and "(clarified)" in patches[1]
    assert strip_timings(rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)) == strip_timings(sampling)
    replayed = rows(tmp_path / RLM_TRACE_FNAME)
    assert strip_timings(replayed) == strip_timings(rows(ra_dir / RLM_TRACE_FNAME))
    assert [row["sample"] for row in replayed if row["event"] == "context_edit"] == [0, 1]
    # the notebook's session, over a copy of the episode's files and the sessions the replay left
    again = tmp_path / "rule_amendment"
    shutil.copytree(ra_dir, again)
    sessions = agent.sessions
    agent, _ = amender(clm_out, 3, unasked)
    kept = agent.prior
    agent.prior, agent.sessions = json.loads((clm_out / "episode_1" / "rule_amendment" / PRIOR_FNAME).read_text())[
        "prior"], sessions
    monkeypatch.setattr(rlm_session, "JudgeModel", lambda backend: RecordedModel(ra_dir / NOTEBOOK_TRACE_FNAME))
    assert agent.posterior_update(trace_path=again / PRIOR_TRACE_FNAME) == kept == (
        f"{NOTEBOOK} 2: sessions unfinished, submitted")
    assert strip_timings(rows(again / NOTEBOOK_TRACE_FNAME)) == strip_timings(rows(ra_dir / NOTEBOOK_TRACE_FNAME))
    assert strip_timings(rows(again / PRIOR_TRACE_FNAME)) == strip_timings(rows(ra_dir / PRIOR_TRACE_FNAME))
    assert unasked.judge.requests == []
