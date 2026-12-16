from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from ruleforge.cli import optimize as cli_optimize
from ruleforge.core.constants import RUN_END_FNAME, RUN_RECORD_DIR
from ruleforge.core.constants import (OPTIMAL_RULE_SET_FNAME, PATCH_ERROR_FNAME, PATCH_FNAME, POSTERIOR_SAMPLE_FNAME,
                                      POSTERIOR_SAMPLING_TRACE_FNAME, PRIME_AGENT_DIRNAME, PRIOR_FNAME,
                                      PRIOR_TRACE_FNAME, REWARD_ALL_FNAME, REWARD_OPTIMAL_FNAME)
from ruleforge.optimize import OptimizeConfig, RAConfig, optimize
from ruleforge.optimize.agents.prime import (PrimeAgentRuleAmendment, PrimeAgentSettings, PrimeAgentUnavailable,
                                             check_patch)
from ruleforge.optimize.agents.prime import amender as prime_amender
from ruleforge.optimize.agents.prime import runner
from ruleforge.optimize.agents.prime.amender import OUTCOME_FNAME, REFINE
from ruleforge.optimize.agents.prime.runner import (EVENTS_FNAME, GRACE_SECONDS, POLL_SECONDS, PREFLIGHT_SECONDS,
                                                    REFINE_CHECK, REFINED_EVENT, SANDBOX, STDERR_FNAME, WORK_DIRNAME,
                                                    SessionResult, answer_checks, interpreter_root, last_event,
                                                    patch_of, preflight, refinement, run_sessions,
                                                    sandbox_environment, session_id, signal_group)
from ruleforge.optimize.agents.prime.settings import LOCAL_HOSTS, OFFLINE, PROVIDER
from ruleforge.optimize.agents.prime.workspace import (CHECK_FNAME, DATA_DIRNAME, GATE, OUTCOME_DATA_DIRNAME,
                                                       PATCH_FNAME as SESSION_PATCH, REQUESTS_DIRNAME,
                                                       RESPONSES_DIRNAME, TASK_FNAME, outcome_text, task_text,
                                                       write_data, write_workspace)
from ruleforge.optimize.agents.psrl_rule_amendment import META_RULES, SEARCH_REPLACE_RULES, ra_sampling_additions
from ruleforge.optimize.agents.rlm import RLMRuleAmendment, RLMSettings
from ruleforge.optimize.agents.rlm.context import build_context, candidates_summary, summary
from ruleforge.optimize.agents.rlm.prompts import _SCREENED, _variables, root_system_prompt
from ruleforge.optimize.config import PRIME_AGENT_KEYS, UNSET_KEYS
from ruleforge.optimize.replay import amender_at, run_config
from ruleforge.optimize.trainer import check_run_inputs
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks import ModelSpecTask, RewardWeights
from ruleforge.tasks.spec import build_task_spec
from tests.support.prime_agent import (BASE_URL, MODEL, Clock, FakePopen, FakeProcess, prime_keys, seen,
                                       wrapper_refusal)
from tests.support.scripted import CLARIFIED, RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency import OPTIMIZE, PANEL, SEED_FILES
from tests.test_optimize_inconsistency_v2 import FEEDBACK, REPO, TERM, recorded_weights, run

RULES = {"Meta-Rule 1": "Rule 2 governs.", "Rule 1": "Be kind.", "Rule 2": "Be brief."}
RULES_TEXT = "Meta-Rule 1: Rule 2 governs.\nRule 1: Be kind.\nRule 2: Be brief."
#: The settings no test runs a session with: their paths name nothing.
SETTINGS = PrimeAgentSettings(dir="/release", kernel_venv="/venv", base_url="http://localhost:8000/v1", model="served")
ACCEPTED = "accepted: the trainer's checks pass"
NO_BLOCK = "No SEARCH/REPLACE block found"

#: A resumed stand-in's completion, and what is recorded of a refining run whose stream holds none.
REFINED = {"scope": "global", "appliedEdits": [{"applied": True}, {"applied": False}]}
#: What a trace says a session with no stream used.
NO_USAGE = {"answers": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
NOT_REFINED = {"completed": False, "scope": None, "applied_edits": 0}
#: The trace's row of a refining session with no stream.
UNREFINED = {**NOT_REFINED, "usage": NO_USAGE}

needs_wrapper = pytest.mark.skipif(wrapper_refusal() is not None,
                                   reason=f"the sandbox wrapper cannot build its root here: {wrapper_refusal()}")


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def between(text: str, start: str, end: str) -> str:
    head = text.index(start) + len(start)
    return text[head:text.index(end, head)]


def holds_a_block(patch: str) -> Optional[str]:
    return None if "SEARCH" in patch else "it holds no block"


def session_settings(root: Path, plan: Optional[Dict[str, Any]] = None, **given: Any) -> PrimeAgentSettings:
    """The settings of sessions run by the stand-in written under `root`."""
    return PrimeAgentSettings.from_config(prime_keys(root, plan, **given))


def session_dir(directory: Path) -> Path:
    """A session's directory, its working directory holding `RULES` as the rule set."""
    write_workspace(directory / WORK_DIRNAME, "TASK", {"rules": RULES})
    return directory


@pytest.fixture(scope="module")
def v2_run(tmp_path_factory):
    """A scripted two-episode run of the plain amender: its directory, its judge and its agent."""
    out = tmp_path_factory.mktemp("plain") / "run"
    judge, agent = run(out)
    return SimpleNamespace(out=out, judge=judge, agent=agent)


def amender(run_dir: Path, episode: int, root: Path, **ra: Any) -> tuple[PrimeAgentRuleAmendment, Path]:
    """The Prime Agent amender as a run's amender stood when `episode` began (`amender_at`), its config adding `ra`
    and its run directory `root / "run"`; and the rule set it revises."""
    def build(task_spec, ra_cfg, backend, *, weights):
        config = OmegaConf.create({**OmegaConf.to_container(ra_cfg), **ra})
        return PrimeAgentRuleAmendment(task_spec, config, backend, weights=weights, output_dir=root / "run")

    return amender_at(run_dir, episode, build_task_spec(run_config(run_dir)), FEEDBACK, amender=build)


# The config


def recorded(**settings: Any) -> Dict[str, Any]:
    config = OptimizeConfig(rule_amendment=RAConfig(inconsistency_weight=0.25, **settings))
    return OmegaConf.to_container(config.to_config(task="modelspec", rules="r.jsonl", seeds={
        "good": "g.jsonl", "bad": "b.jsonl"}))["rule_amendment"]


def test_with_the_prime_agent_amender_off_a_run_records_none_of_its_keys_and_with_it_on_every_key():
    off, on = recorded(), recorded(prime_agent=True, prime_agent_model="served")
    assert not {"prime_agent", *PRIME_AGENT_KEYS} & set(off)
    assert recorded(prime_agent_dir="/release", prime_agent_max_turns=3, prime_agent_sandbox=False) == off
    assert on == {**off, "prime_agent": True, **{key: getattr(RAConfig(), key) for key in PRIME_AGENT_KEYS},
                  "prime_agent_model": "served"}
    assert UNSET_KEYS["rule_amendment"]["prime_agent"] is False


def test_the_sweep_s_keys_and_the_settings_fields_are_the_config_s_in_its_order():
    assert len(PRIME_AGENT_KEYS) == 13 and all(key.startswith("prime_agent_") for key in PRIME_AGENT_KEYS)
    named = [key for key in cli_optimize.UNNAMED_SETTINGS if key.startswith("rule_amendment.prime_agent")]
    assert named == ["rule_amendment.prime_agent", *(f"rule_amendment.{key}" for key in PRIME_AGENT_KEYS)]
    assert [item.name for item in dataclasses.fields(PrimeAgentSettings)] == [
        key[len("prime_agent_"):] for key in PRIME_AGENT_KEYS]
    assert cli_optimize._adding("rule_amendment.prime_agent_model") == "++"


def test_the_keys_added_to_a_composed_config_convert_to_the_dataclass_and_the_settings():
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
            config = compose(config_name="config", overrides=[
                "task=modelspec/openai_inconsistency_v2", "++rule_amendment.prime_agent=true",
                "++rule_amendment.prime_agent_dir=/release", "++rule_amendment.prime_agent_kernel_venv=/venv",
                "++rule_amendment.prime_agent_base_url=http://localhost:8000/v1",
                "++rule_amendment.prime_agent_model=served", "++rule_amendment.prime_agent_max_turns=7"])
    finally:
        GlobalHydra.instance().clear()
    amendment = OmegaConf.to_container(config.rule_amendment)
    built = RAConfig(**{key: value for key, value in amendment.items() if key != "initial_rule_set_path"})
    assert (built.prime_agent, built.prime_agent_max_turns) == (True, 7)
    assert PrimeAgentSettings.from_config(config.rule_amendment) == dataclasses.replace(SETTINGS, max_turns=7)


def test_with_the_amender_off_a_run_that_names_its_keys_writes_and_sends_what_one_that_names_none_does(v2_run,
                                                                                                         tmp_path):
    out = tmp_path / "run"
    judge, agent = run(out, prime_agent=False, prime_agent_dir="/release", prime_agent_max_turns=3,
                       prime_agent_sandbox=False)
    assert agent.requests == v2_run.agent.requests and judge.requests == v2_run.judge.requests

    def files(root: Path) -> Dict[str, bytes]:
        # the run record names the run's own directory, and a timing file holds measured seconds
        return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*"))
                if path.is_file() and path.name not in ("run.json", "evaluation_time.jsonl")}

    assert files(out) == files(v2_run.out)
    amendments = [json.loads((root / ".ruleforge-optimize" / "run.json").read_text())["config"]["rule_amendment"]
                  for root in (out, v2_run.out)]
    assert ({**amendments[0], "initial_rule_set_path": None} == {**amendments[1], "initial_rule_set_path": None})
    assert not (out / PRIME_AGENT_DIRNAME).exists()


REFUSED = [
    ({"dir": ""}, "prime_agent_dir is unset"), ({"kernel_venv": ""}, "prime_agent_kernel_venv is unset"),
    ({"base_url": ""}, "prime_agent_base_url is unset"), ({"model": ""}, "prime_agent_model is unset"),
    ({"model": 7}, "prime_agent_model is unset"),
    ({"context_window": 0}, "prime_agent_context_window=0"),
    ({"max_new_tokens": True}, "prime_agent_max_new_tokens=True"), ({"max_turns": -1}, "prime_agent_max_turns=-1"),
    ({"max_tokens": 1.5}, "prime_agent_max_tokens=1.5"),
    ({"step_wall_seconds": 0}, "prime_agent_step_wall_seconds=0"), ({"step_wall_seconds": float("inf")}, "finite"),
    ({"step_wall_seconds": True}, "prime_agent_step_wall_seconds=True"),
    ({"step_wall_seconds": "soon"}, "prime_agent_step_wall_seconds='soon'"),
    ({"refine": "false"}, "prime_agent_refine='false'"), ({"sandbox": 0}, "prime_agent_sandbox=0"),
    ({"provider": ""}, "prime_agent_provider is unset"), ({"thinking": "some"}, "prime_agent_thinking='some'"),
    ({"provider": "openai"}, "names an endpoint no session would call"),
    ({"provider": "another", "base_url": ""}, "it is 'endpoint' or one of openai"),
    ({"provider": "openai", "base_url": "", "sandbox": False}, "can read the trainer's environment"),
]


@pytest.mark.parametrize("given, match", REFUSED)
def test_an_unset_path_url_or_model_or_a_number_out_of_its_range_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(SETTINGS, **given)


def refused_start(out: Path, match: str, **amendment: Any) -> None:
    """`optimize` with `amendment` is refused with `match` before it claims `out` or asks either model anything."""
    judge, agent = ScriptedJudge(RuleForgeScript()), ScriptedJudge(RuleForgeScript())
    with pytest.raises(ValueError, match=match):
        optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out,
                 config=OptimizeConfig(max_episodes=1, judge_types=PANEL, rule_amendment=RAConfig(**amendment)))
    assert not out.exists() and not judge.requests and not agent.requests


@pytest.mark.parametrize("given, match", [({}, "prime_agent_dir is unset"), *REFUSED])
def test_a_run_whose_settings_are_refused_does_not_start(tmp_path, given, match):
    valid = {"prime_agent_dir": "/release", "prime_agent_kernel_venv": "/venv", "prime_agent_base_url": BASE_URL,
             "prime_agent_model": MODEL} if given else {}
    refused_start(tmp_path / "run", match, prime_agent=True,
                  **{**valid, **{f"prime_agent_{name}": value for name, value in given.items()}})


def test_a_run_with_both_the_prime_agent_and_the_repl_amender_does_not_start(tmp_path):
    refused_start(tmp_path / "run", "prime_agent and rule_amendment.rlm each sample the candidate patches: set one",
                  rlm=True, **prime_keys(tmp_path))


def test_the_run_s_checks_accept_the_amender_with_its_settings_and_pass_over_them_with_it_off(tmp_path):
    def checked(**amendment: Any):
        config = OptimizeConfig(rule_amendment=RAConfig(**amendment)).to_config(
            task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
        return check_run_inputs(config, OPTIMIZE / "rules.jsonl")

    assert checked(**prime_keys(tmp_path)) == checked() == checked(prime_agent_max_turns=0)


# The settings


def test_the_settings_read_a_config_s_keys_and_its_defaults_for_the_rest():
    given = {"prime_agent_dir": "/release", "prime_agent_kernel_venv": "/venv", "prime_agent_base_url": "URL",
             "prime_agent_model": "served", "prime_agent_max_turns": None, "prime_agent_sandbox": False}
    for config in (given, OmegaConf.create(given)):
        settings = PrimeAgentSettings.from_config(config)
        assert settings == PrimeAgentSettings(dir="/release", kernel_venv="/venv", base_url="URL", model="served",
                                              sandbox=False)
    assert (settings.context_window, settings.max_new_tokens, settings.max_turns, settings.max_tokens,
            settings.step_wall_seconds, settings.refine) == (131072, 8192, 60, 4000000, 2400.0, True)
    assert settings.binary == Path("/release/prime-agent")
    assert settings.record() == {key[len("prime_agent_"):]: getattr(RAConfig(), key) for key in PRIME_AGENT_KEYS} | {
        "dir": "/release", "kernel_venv": "/venv", "base_url": "URL", "model": "served", "sandbox": False}


def test_the_models_file_names_the_endpoint_as_the_one_provider_and_model_with_its_window_and_output_ceiling():
    settings = dataclasses.replace(SETTINGS, context_window=4096, max_new_tokens=512)
    assert PROVIDER == "endpoint" and settings.models() == {"providers": {"endpoint": {
        "baseUrl": "http://localhost:8000/v1", "apiKey": "EMPTY", "api": "openai-completions",
        "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": False,
                   "maxTokensField": "max_tokens"},
        "models": [{"id": "served", "reasoning": False, "input": ["text"], "contextWindow": 4096,
                    "maxTokens": 512}]}}}


def test_a_provider_of_prime_agent_s_own_serves_the_model_without_an_endpoint():
    """No endpoint is named in the settings, and models.json gives the provider the relay's address; the sessions ask
    the provider for the model at the thinking level, and the settings say the model is not served here (the trainer
    then asks for the spend)."""
    hosted = dataclasses.replace(SETTINGS, provider="openai", base_url="", model="gpt-x", thinking="medium")
    assert SETTINGS.served_here and not hosted.served_here
    assert hosted.models("http://127.0.0.1:9/v1") == {"providers": {"openai": {"baseUrl": "http://127.0.0.1:9/v1"}}}
    with pytest.raises(ValueError, match="reached through a relay"):
        hosted.models()
    assert hosted.agent_settings() == {"defaultProvider": "openai", "defaultModel": "gpt-x",
                                       "telemetry": {"enabled": False, "noticeShown": True}}
    assert hosted.command(["@task.md"])[:9] == ["/release/prime-agent", "--mode", "json", "--provider", "openai",
                                                "--model", "gpt-x", "--thinking", "medium"]
    assert (hosted.record()["provider"], hosted.record()["thinking"], SETTINGS.record()["thinking"]) == (
        "openai", "medium", "off")


def test_a_run_whose_sessions_a_provider_bills_starts_only_with_its_spend_confirmed(tmp_path, monkeypatch):
    """The judge and the agents are free here: the sessions alone would be billed, and nothing is asked first."""
    from ruleforge.judges.batch_api import BatchSpendNotConfirmed

    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-providers-key")
    monkeypatch.setattr(prime_amender, "preflight", lambda settings, agent_dir: None)
    judge = ScriptedJudge(RuleForgeScript())
    hosted = {**prime_keys(tmp_path, sandbox=True), "prime_agent_base_url": "", "prime_agent_provider": "openai"}
    with pytest.raises(BatchSpendNotConfirmed, match="spends money"):
        optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, seeds=SEED_FILES, out=tmp_path / "run",
                 config=OptimizeConfig(max_episodes=1, judge_types=PANEL, rule_amendment=RAConfig(**hosted)))
    assert not judge.requests


def test_a_session_s_usage_is_what_its_stream_s_assistant_answers_report(tmp_path):
    from ruleforge.optimize.agents.prime.runner import usage

    events = tmp_path / "events.jsonl"
    rows = [{"type": "session", "id": "s"},
            {"type": "message_end", "message": {"role": "user", "usage": {"input": 99}}},
            {"type": "message_end", "message": {"role": "assistant", "usage": {
                "input": 100, "output": 7, "cacheRead": 40, "cost": {"total": 0.0011}}}},  # a cost is not read
            {"type": "message_end", "message": {"role": "assistant", "usage": {"input": 5, "output": True}}},
            {"type": "message_end", "message": {"role": "assistant"}}]
    events.write_text("not json\n" + "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert usage(events) == {"answers": 2, "input_tokens": 105, "cached_input_tokens": 40, "output_tokens": 7}
    assert usage(tmp_path / "absent.jsonl") == {"answers": 0, "input_tokens": 0, "cached_input_tokens": 0,
                                                "output_tokens": 0}


def test_the_agent_settings_default_to_the_endpoint_s_model_and_turn_telemetry_off():
    assert SETTINGS.agent_settings() == {"defaultProvider": "endpoint", "defaultModel": "served",
                                         "telemetry": {"enabled": False, "noticeShown": True}}


def test_a_first_session_s_command_is_autonomous_until_its_gate_passes_or_a_limit_is_reached():
    settings = dataclasses.replace(SETTINGS, max_turns=7, max_tokens=900, step_wall_seconds=1.5)
    assert settings.command(["@task.md"], gate="python3 check_patch.py patch.txt") == [
        "/release/prime-agent", "--mode", "json", "--provider", "endpoint", "--model", "served", "--thinking", "off",
        "--autonomous", "--autonomous-gate", "python3 check_patch.py patch.txt", "--autonomous-max-turns", "7",
        "--autonomous-max-tokens", "900", "--autonomous-timeout-ms", "1500", "-p", "@task.md"]


def test_a_resumed_session_s_command_names_its_id_and_its_prompts_and_is_not_autonomous():
    assert SETTINGS.command(["@outcome.md", "/refine --global"], resume="session-7") == [
        "/release/prime-agent", "--mode", "json", "--provider", "endpoint", "--model", "served", "--thinking", "off",
        "--resume", "session-7", "-p", "@outcome.md", "/refine --global"]


def test_a_session_s_environment_names_the_agent_directory_its_home_the_kernel_venv_and_no_network_service():
    assert SETTINGS.environment(Path("/run/prime_agent"), {"PATH": "/usr/bin"}) == {
        "PI_OFFLINE": "1", "DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0", "PI_SKIP_VERSION_CHECK": "1",
        "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1",
        "PRIME_AGENT_CODING_AGENT_DIR": "/run/prime_agent", "HOME": "/run/prime_agent",
        "PRIME_AGENT_KERNEL_VENV": "/venv"}
    assert OFFLINE == {"PI_OFFLINE": "1", "DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0",
                       "PI_SKIP_VERSION_CHECK": "1"}


def test_the_local_hosts_are_added_to_those_the_environment_reaches_without_a_proxy():
    added = SETTINGS.environment(Path("/run/prime_agent"), {"NO_PROXY": "node1,.cluster.example", "no_proxy": ""})
    assert (added["NO_PROXY"], added["no_proxy"]) == ("node1,.cluster.example,localhost,127.0.0.1", LOCAL_HOSTS)


# The working directory


@pytest.mark.parametrize("weights", [RewardWeights(), FEEDBACK])
def test_the_task_states_the_task_the_patch_format_the_files_and_the_gate_command(weights):
    task = task_text(weights, "ENVIRONMENT", "Rule 1: Be kind.", "PRIOR", "Trajectory 0: total reward 0.5\n")
    assert task.startswith("# Task\nYou are an expert at revising rules") and META_RULES in task
    assert "held in the JSON files of `data/`; its details are only there: read them with code." in task
    assert ("one of which is the inconsistency rate" in task) == weights.inconsistency_feedback
    assert ra_sampling_additions(weights) in task
    assert GATE == "python3 check_patch.py patch.txt"
    assert ("Write your revision to `patch.txt` in this directory, as one or more *SEARCH/REPLACE blocks* against "
            "the previous rule set (the rules of `data/rules.json`, one `<rule id>: <text>` per line, as shown "
            "below). Run `python3 check_patch.py patch.txt` to ask whether the patch is accepted") in task
    assert f"# Patch Format\n{SEARCH_REPLACE_RULES}\n\n# Environment Description Given to the Agent\n" in task
    assert task.endswith(
        "# Environment Description Given to the Agent\nENVIRONMENT\n\n# Previous Rule Set\nRule 1: Be kind.\n"
        "# Agent's Current Knowledge About the Optimal Rule Set\nPRIOR\n\n# Rewards of the Trajectories (their "
        "details are in `data/history.json` and `data/candidates.json`)\nTrajectory 0: total reward 0.5\n")
    sections = ["# Task\n", "# Files\n", "# Your Answer\n", "# Patch Format\n", "# Environment Description",
                "# Previous Rule Set\n", "# Agent's Current Knowledge", "# Rewards of the Trajectories"]
    assert [task.count(section) for section in sections] == [1] * len(sections)
    assert sorted(sections, key=task.index) == sections


@pytest.mark.parametrize("weights", [RewardWeights(), TERM, FEEDBACK])
@pytest.mark.parametrize("screened", [False, True])
def test_the_task_describes_the_evidence_as_the_repl_amender_s_root_prompt_does(weights, screened):
    task = task_text(weights, "ENVIRONMENT", "RULES\n", "PRIOR", "SUMMARY\n", screened)
    described = between(task, "# Files\nEach of these is the JSON file `data/<name>.json`:\n", "\n\n# Your Answer")
    root = root_system_prompt(weights, RLMSettings(), "ENVIRONMENT", screened=screened)
    assert described == between(root, "\nVariables:\n", "\n\nFunctions:\n") == _variables(weights, screened)
    assert (_SCREENED in described) == screened and ("`intent_rubric`: {score: text}" in described) == (
        weights.intent > 0)


def test_a_working_directory_holds_the_task_one_json_file_per_variable_and_the_check_script(tmp_path):
    work = tmp_path / "session_0" / "work"
    context = {"rules": {"Rule 1": "Sé amable."}, "history": [{"index": 0, "reward": {"effective": 0.5}}],
               "candidates": [], "scenarios": {}, "intent_rubric": {"0": "kept"}}
    write_workspace(work, "TASK", context)
    assert sorted(path.name for path in work.iterdir()) == [
        "check_patch.py", "data", "requests", "responses", "task.md"]
    assert (work / TASK_FNAME).read_text(encoding="utf-8") == "TASK"
    assert {path.name: json.loads(path.read_text(encoding="utf-8")) for path in (work / DATA_DIRNAME).iterdir()} == {
        f"{name}.json": value for name, value in context.items()}
    assert (work / DATA_DIRNAME / "rules.json").read_text(encoding="utf-8") == '{\n "Rule 1": "Sé amable."\n}\n'
    assert (work / CHECK_FNAME).read_bytes() == Path(check_patch.__file__).read_bytes()
    assert not list((work / REQUESTS_DIRNAME).iterdir()) and not list((work / RESPONSES_DIRNAME).iterdir())


def test_the_outcome_names_the_session_s_candidate_what_became_of_it_and_every_candidate():
    assert outcome_text(1, "It was not scored.", "Candidate 0: total reward 0.5 (kept)\nCandidate 1: not scored\n") == (
        "# The Episode's Outcome\nYour patch was candidate 1. It was not scored.\n\nEvery candidate of the episode:\n"
        "Candidate 0: total reward 0.5 (kept)\nCandidate 1: not scored\n\nThe files of `outcome/` hold the evidence as "
        "it stands now, under the names `data/` has: `outcome/candidates.json` is this episode's candidates, yours among "
        "them, with their rewards and per-scenario readings. `data/` is as it was before your patch was scored: its "
        "candidates are the episode's before this one, not yours.\n\nConsider what this shows about how to revise "
        "this rule set and how to work on this task: what helped, what did not, and what a later session should do "
        "differently.")
    assert (DATA_DIRNAME, OUTCOME_DATA_DIRNAME) == ("data", "outcome")


# The patch check


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The check script as a session's working directory holds it, the trainer answering whenever it waits: the
    working directory, the patches the trainer was asked about and the script's clock."""
    work = tmp_path / "work"
    write_workspace(work, "TASK", {})
    asked: List[str] = []

    def gate(patch: str) -> Optional[str]:
        asked.append(patch)
        return holds_a_block(patch)

    clock = Clock(on_sleep=lambda now: answer_checks(work, gate))
    # the script finds its directory from its own file, which a session's copy is
    monkeypatch.setattr(check_patch, "__file__", str(work / CHECK_FNAME))
    monkeypatch.setattr(check_patch, "time", SimpleNamespace(monotonic=clock, sleep=clock.sleep))
    return SimpleNamespace(work=work, asked=asked, clock=clock)


@pytest.mark.parametrize("patch, code, printed", [
    ("<<<<<<< SEARCH", 0, ACCEPTED), ("Rule 1: no block", 1, "refused: it holds no block")])
def test_the_check_script_prints_the_trainer_s_verdict_and_exits_0_only_for_an_accepted_patch(script, capsys, patch,
                                                                                               code, printed):
    (script.work / "draft.txt").write_text(patch, encoding="utf-8")
    assert check_patch.main(["check_patch.py", str(script.work / "draft.txt")]) == code
    assert capsys.readouterr().out == printed + "\n"
    assert script.asked == [patch] and script.clock.sleeps == [0.2]
    assert not list((script.work / REQUESTS_DIRNAME).iterdir())


def test_the_check_script_without_a_path_reads_the_patch_beside_it(script, capsys):
    (script.work / SESSION_PATCH).write_text("<<<<<<< SEARCH", encoding="utf-8")
    assert check_patch.main(["check_patch.py"]) == 0 and capsys.readouterr().out == ACCEPTED + "\n"


def test_the_check_script_refuses_a_patch_file_it_cannot_read_without_asking_the_trainer(script, capsys):
    assert check_patch.main(["check_patch.py", str(script.work / "absent.txt")]) == 1
    printed = capsys.readouterr().out
    assert printed.startswith(f"refused: {script.work / 'absent.txt'} cannot be read (")
    assert not script.asked and not script.clock.sleeps and not list((script.work / REQUESTS_DIRNAME).iterdir())


def test_the_check_script_refuses_a_patch_the_trainer_gives_no_verdict_on_within_its_wait(script, capsys,
                                                                                        monkeypatch):
    script.clock.on_sleep = None
    monkeypatch.setattr(check_patch, "WAIT_SECONDS", 0.5)
    (script.work / SESSION_PATCH).write_text("<<<<<<< SEARCH", encoding="utf-8")
    assert check_patch.main(["check_patch.py"]) == 1
    assert capsys.readouterr().out == "refused: the trainer gave no verdict in 0.5 seconds\n"
    assert script.clock.sleeps == [0.2, 0.2, 0.2]
    [left] = (script.work / REQUESTS_DIRNAME).iterdir()
    assert left.suffix == ".patch" and left.read_text(encoding="utf-8") == "<<<<<<< SEARCH"


def test_the_copied_check_script_runs_by_itself_and_exits_1_for_a_patch_it_cannot_read(tmp_path):
    write_workspace(tmp_path / "work", "TASK", {})
    done = subprocess.run([sys.executable, CHECK_FNAME, "absent.txt"], cwd=tmp_path / "work", capture_output=True,
                          text=True)
    assert done.returncode == 1 and done.stdout.startswith("refused: absent.txt cannot be read (")


def test_each_patch_left_for_the_trainer_is_answered_once_with_the_gate_s_verdict_and_removed(tmp_path):
    work = session_dir(tmp_path) / WORK_DIRNAME
    requests, responses = work / REQUESTS_DIRNAME, work / RESPONSES_DIRNAME
    (requests / "a.patch").write_text("<<<<<<< SEARCH", encoding="utf-8")
    (requests / "b.patch").write_bytes(b"no block \xff")
    (requests / "c.tmp").write_text("half written", encoding="utf-8")
    asked: List[str] = []

    def gate(patch: str) -> Optional[str]:
        asked.append(patch)
        return holds_a_block(patch)

    assert answer_checks(work, gate) == 2 and asked == ["<<<<<<< SEARCH", "no block \ufffd"]
    assert json.loads((responses / "a.json").read_text()) == {"accepted": True, "message": ACCEPTED}
    assert json.loads((responses / "b.json").read_text()) == {"accepted": False,
                                                              "message": "refused: it holds no block"}
    assert [path.name for path in requests.iterdir()] == ["c.tmp"]
    assert sorted(path.name for path in responses.iterdir()) == ["a.json", "b.json"]
    assert answer_checks(work, gate) == 0 and len(asked) == 2


def test_a_session_that_removed_or_replaced_the_check_s_directories_has_the_trainer_touch_nothing_elsewhere(
        tmp_path):
    """The directories are the session's to do with as its model writes; the trainer's loop goes on past them."""
    work = session_dir(tmp_path / "session") / WORK_DIRNAME
    requests, responses = work / REQUESTS_DIRNAME, work / RESPONSES_DIRNAME
    elsewhere = tmp_path / "the trainer's own"
    elsewhere.mkdir()
    (elsewhere / "kept.patch").write_text("<<<<<<< SEARCH")
    # a directory under a request's name is passed over, and the request beside it answered
    (requests / "d.patch").mkdir()
    (requests / "a.patch").write_text("<<<<<<< SEARCH")
    # a link under an answer's pending name is replaced, not written through
    (responses / "a.tmp").symlink_to(elsewhere / "written")
    (requests / "b.patch").write_text("<<<<<<< SEARCH")
    assert answer_checks(work, holds_a_block) == 2
    assert sorted(path.name for path in responses.iterdir()) == ["a.json", "b.json"]
    assert [path.name for path in requests.iterdir()] == ["d.patch"] and not (elsewhere / "written").exists()
    (requests / "d.patch").rmdir()
    # a verdict that could not be put in place leaves its request to be answered at the next look
    (requests / "e.patch").write_text("<<<<<<< SEARCH")
    replace, failed = os.replace, []

    def once(*args, **named):
        if not failed:
            failed.append(args)
            raise OSError("no space left")
        return replace(*args, **named)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(runner.os, "replace", once)
        assert answer_checks(work, holds_a_block) == 0 and (requests / "e.patch").exists()
        assert answer_checks(work, holds_a_block) == 1 and not (requests / "e.patch").exists()
    assert json.loads((responses / "e.json").read_text())["accepted"] is True
    # the responses directory removed, or a link: nothing is read, removed or written
    for path in list(responses.iterdir()):
        path.unlink()
    responses.rmdir()
    (requests / "c.patch").write_text("<<<<<<< SEARCH")
    assert answer_checks(work, holds_a_block) == 0 and (requests / "c.patch").exists()
    responses.symlink_to(elsewhere, target_is_directory=True)
    assert answer_checks(work, holds_a_block) == 0 and (requests / "c.patch").exists()
    assert sorted(path.name for path in elsewhere.iterdir()) == ["kept.patch"]
    # the requests directory a link: the files it leads to are not removed
    responses.unlink()
    responses.mkdir()
    (requests / "c.patch").unlink()
    requests.rmdir()
    requests.symlink_to(elsewhere, target_is_directory=True)
    assert answer_checks(work, holds_a_block) == 0
    assert (elsewhere / "kept.patch").exists() and not list(responses.iterdir())


def test_the_evidence_and_the_outcome_replace_a_link_a_session_left_under_their_names(v2_run, tmp_path,
                                                                                      monkeypatch):
    elsewhere = tmp_path / "the trainer's own"
    elsewhere.mkdir()
    (elsewhere / "rules.json").write_text("kept")
    work = tmp_path / "work"
    work.mkdir()
    (work / "linked").symlink_to(elsewhere, target_is_directory=True)
    write_data(work / "linked", {"rules": RULES})
    assert not (work / "linked").is_symlink() and json.loads((work / "linked" / "rules.json").read_text()) == RULES
    (work / "linked" / "rules.json").unlink()
    (work / "linked" / "rules.json").symlink_to(elsewhere / "rules.json")
    write_data(work / "linked", {"rules": RULES})
    assert not (work / "linked" / "rules.json").is_symlink() and (elsewhere / "rules.json").read_text() == "kept"
    # the outcome a refining session is told, where its first run left a link under the file's name
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path))
    ra_dir = tmp_path / "run" / "episode_2" / "rule_amendment"
    shutil.copytree(v2_run.out / "episode_1" / "rule_amendment", ra_dir)
    agent.directories = {0: ra_dir / PRIME_AGENT_DIRNAME / "session_0"}
    session_work = session_dir(agent.directories[0]) / WORK_DIRNAME
    (session_work / OUTCOME_FNAME).symlink_to(elsewhere / "outcome")
    agent.results = {0: SessionResult(0, 1.0, "first")}
    monkeypatch.setattr(prime_amender, "run_sessions", lambda settings, commands, directories, **named: {
        index: SessionResult(0, 1.0, None) for index in commands})
    agent.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME)
    assert not (session_work / OUTCOME_FNAME).is_symlink() and not (elsewhere / "outcome").exists()
    assert "The Episode's Outcome" in (session_work / OUTCOME_FNAME).read_text()


# The sessions


def test_sessions_run_at_once_in_their_working_directories_and_their_patch_checks_are_answered(tmp_path):
    settings = session_settings(tmp_path, {"session_1": "refuse", "session_2": "silent"})
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    directories = {index: session_dir(tmp_path / f"session_{index}") for index in range(3)}
    command = settings.command([f"@{TASK_FNAME}"], gate=GATE)
    results = run_sessions(settings, {index: command for index in directories}, directories, agent_dir=agent_dir,
                           gate=holds_a_block)
    assert {index: (result.exit_code, result.checks, result.session_id) for index, result in results.items()} == {
        0: (0, 2, "stand-in-session_0"), 1: (1, 1, "stand-in-session_1"), 2: (3, 0, None)}
    assert all(0 < result.wall_s < 60 for result in results.values())
    started = {index: seen(directory / WORK_DIRNAME)[0] for index, directory in directories.items()}
    for index, directory in directories.items():
        assert started[index]["cwd"] == os.path.realpath(directory / WORK_DIRNAME)
        assert started[index]["argv"] == command[1:]
        environment = started[index]["environment"]
        assert settings.environment(agent_dir, os.environ).items() <= environment.items()
        assert environment["PATH"] == os.environ["PATH"]
        assert not [key for key in environment if key.startswith("SANDBOX_")]
        assert environment["NO_PROXY"].endswith(LOCAL_HOSTS) and environment["no_proxy"].endswith(LOCAL_HOSTS)
    assert started[1]["started"] < started[0]["ended"] and started[0]["started"] < started[1]["ended"]
    assert rows(directories[0] / EVENTS_FNAME) == [
        {"type": "session", "id": "stand-in-session_0"},
        {"type": "gate", "code": 1, "out": "refused: it holds no block"}, {"type": "gate", "code": 0, "out": ACCEPTED}]
    assert (directories[0] / STDERR_FNAME).read_text() == ""
    assert (directories[2] / EVENTS_FNAME).read_text() == ""
    assert (directories[2] / STDERR_FNAME).read_text() == "no session started\n"
    patches = [patch_of(directory) for directory in directories.values()]
    assert patches[0].endswith(f"Rule 1: Be kind. {CLARIFIED}\n>>>>>>> REPLACE") and patches[1:] == ["no block", None]
    work = directories[0] / WORK_DIRNAME
    assert not list((work / REQUESTS_DIRNAME).iterdir()) and len(list((work / RESPONSES_DIRNAME).iterdir())) == 2


@pytest.fixture
def faked(tmp_path, monkeypatch):
    """`run_sessions` over fake processes on a fake clock, their process groups signalled through the fake too: the
    calls that started them, how they ended and their directories."""
    def started(processes: List[Any], clock: Clock, *, root: Path = tmp_path, gate=holds_a_block,
                **given: Any) -> tuple[FakePopen, Dict[int, SessionResult], Dict[int, Path]]:
        popen = FakePopen(processes)
        monkeypatch.setattr(runner.os, "killpg", popen.killpg)
        return popen, *run_fakes(root, popen, clock, gate, **given)

    return started


def run_fakes(tmp_path: Path, popen: FakePopen, clock: Clock, gate, **given: Any
              ) -> tuple[Dict[int, SessionResult], Dict[int, Path]]:
    settings = dataclasses.replace(SETTINGS, **given)
    directories = {index: session_dir(tmp_path / f"session_{index}") for index in range(len(popen.processes))}
    results = run_sessions(settings, {index: ["prime-agent", "-p", f"prompt {index}"] for index in directories},
                           directories, agent_dir=tmp_path / "agent", gate=gate, popen=popen, clock=clock,
                           sleep=clock.sleep)
    return results, directories


def test_a_session_still_running_at_the_step_s_wall_budget_is_terminated_and_killed_after_the_grace_period(faked,
                                                                                                         caplog):
    clock = Clock()
    stuck, done = FakeProcess(clock), FakeProcess(clock, ends=1.0, code=2)
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        _, results, _ = faked([stuck, done], clock, sandbox=False, step_wall_seconds=10)
    assert (results[1].exit_code, results[1].session_id, results[1].checks) == (2, None, 0)
    assert results[1].wall_s == pytest.approx(1.0, abs=POLL_SECONDS) and done.signals == []
    assert [name for name, _ in stuck.signals] == ["SIGTERM", "SIGKILL", "wait"]
    assert stuck.signals[0][1] == pytest.approx(10, abs=POLL_SECONDS)
    assert stuck.signals[1][1] == pytest.approx(10 + GRACE_SECONDS, abs=POLL_SECONDS) and GRACE_SECONDS == 30
    assert results[0].exit_code is None and results[0].wall_s == stuck.signals[1][1]
    assert set(clock.sleeps) == {POLL_SECONDS}
    assert caplog.text.count("the step's wall budget ran out with 1 sessions running") == 1


def test_a_session_that_ends_once_terminated_is_not_killed_and_keeps_its_exit_code(faked):
    clock = Clock()
    yielding = FakeProcess(clock, yields=True)
    _, results, _ = faked([yielding], clock, sandbox=False, step_wall_seconds=10)
    assert [name for name, _ in yielding.signals] == ["SIGTERM"] and results[0].exit_code == -15
    assert results[0].wall_s == pytest.approx(10 + POLL_SECONDS, abs=POLL_SECONDS)


def test_a_patch_left_while_a_session_runs_is_answered_at_the_next_look_and_counted_for_its_session(faked,
                                                                                                    tmp_path):
    def leave(now: float) -> None:
        if len(clock.sleeps) in (2, 4):
            (tmp_path / "session_1" / WORK_DIRNAME / REQUESTS_DIRNAME / f"{len(clock.sleeps)}.patch").write_text(
                "<<<<<<< SEARCH" if len(clock.sleeps) == 4 else "no block")

    clock = Clock(on_sleep=leave)
    _, results, directories = faked([FakeProcess(clock, ends=2.0), FakeProcess(clock, ends=2.0)], clock,
                                    sandbox=False)
    assert (results[0].checks, results[1].checks) == (0, 2)
    responses = directories[1] / WORK_DIRNAME / RESPONSES_DIRNAME
    assert [json.loads((responses / f"{name}.json").read_text())["accepted"] for name in (2, 4)] == [False, True]


def test_a_session_is_started_in_its_working_directory_with_its_streams_and_under_the_wrapper_with_the_sandbox_on(
        faked, tmp_path):
    for sandbox in (False, True):
        clock = Clock()
        root = tmp_path / str(sandbox)
        popen, results, directories = faked([FakeProcess(clock, ends=0.0)], clock, root=root, sandbox=sandbox)
        [call] = popen.calls
        work = directories[0] / WORK_DIRNAME
        command = ["prime-agent", "-p", "prompt 0"]
        assert call["command"] == ([str(SANDBOX), *command] if sandbox else command) and call["cwd"] == str(work)
        assert call["stdin"] == subprocess.DEVNULL and call["start_new_session"] is True
        assert Path(call["stdout"].name) == directories[0] / EVENTS_FNAME and call["stdout"].closed
        assert Path(call["stderr"].name) == directories[0] / STDERR_FNAME and call["stderr"].closed
        environment = call["env"]
        assert SETTINGS.environment(root / "agent", os.environ).items() <= environment.items()
        assert environment["PATH"] == os.environ["PATH"]
        wrapper = {key: value for key, value in environment.items() if key.startswith("SANDBOX_")}
        assert wrapper == ({"SANDBOX_RO": f"/release:/venv:{interpreter_root('/venv')}",
                            "SANDBOX_RW": f"{work}:{root / 'agent'}", "SANDBOX_CWD": str(work)} if sandbox else {})
        assert wrapper == sandbox_environment(dataclasses.replace(SETTINGS, sandbox=sandbox), work=work,
                                              agent_dir=root / "agent")
        assert results[0].exit_code == 0 and clock.sleeps == []
    assert SANDBOX.is_file() and os.access(SANDBOX, os.X_OK) and SANDBOX.with_name("sandbox_inner.sh").is_file()


def test_a_patch_check_that_fails_kills_the_sessions_still_running_and_closes_their_streams(tmp_path, monkeypatch):
    def broken(patch: str) -> Optional[str]:
        raise RuntimeError("the gate broke")

    clock = Clock()
    process = FakeProcess(clock)
    popen = FakePopen([process])
    monkeypatch.setattr(runner.os, "killpg", popen.killpg)
    directory = session_dir(tmp_path / "session_0")
    (directory / WORK_DIRNAME / REQUESTS_DIRNAME / "a.patch").write_text("x")
    with pytest.raises(RuntimeError, match="the gate broke"):
        run_sessions(dataclasses.replace(SETTINGS, sandbox=False), {0: ["prime-agent"]}, {0: directory},
                     agent_dir=tmp_path / "agent", gate=broken, popen=popen, clock=clock, sleep=clock.sleep)
    assert [name for name, _ in process.signals] == ["SIGKILL", "wait"]
    assert popen.calls[0]["stdout"].closed and popen.calls[0]["stderr"].closed


def test_a_session_that_cannot_be_started_kills_those_started_before_it_and_closes_every_stream(tmp_path,
                                                                                                monkeypatch):
    clock = Clock()
    first = FakeProcess(clock)
    popen = FakePopen([first, OSError("no more processes"), FakeProcess(clock)])
    monkeypatch.setattr(runner.os, "killpg", popen.killpg)
    with pytest.raises(OSError, match="no more processes"):
        run_fakes(tmp_path, popen, clock, holds_a_block, sandbox=False)
    assert [name for name, _ in first.signals] == ["SIGKILL", "wait"] and clock.sleeps == []
    assert len(popen.calls) == 2 and all(call[stream].closed for call in popen.calls
                                         for stream in ("stdout", "stderr"))


def test_a_signal_reaches_a_session_s_whole_process_group_and_a_group_that_is_gone_is_passed_over():
    session = subprocess.Popen(["sh", "-c", "sleep 300 & wait"], start_new_session=True)
    signal_group(session, signal.SIGKILL)
    assert session.wait() == -signal.SIGKILL
    gone(session.pid, group=True)
    signal_group(session, signal.SIGKILL)


def gone(pid: int, *, group: bool = False) -> None:
    """Wait until a process (or every process of its group) no longer exists; one left over fails the test."""
    for _ in range(1000):
        try:
            (os.killpg if group else os.kill)(pid, 0)
        except ProcessLookupError:
            return
        # a killed process exists until its parent, or the system's reaper, has waited for it
        time.sleep(0.01)
    pytest.fail(f"process {pid} is still there")


def test_a_session_killed_at_the_wall_budget_takes_the_processes_it_started_with_it(tmp_path):
    settings = session_settings(tmp_path, {"session_0": "hang"}, step_wall_seconds=GRACE_SECONDS)
    directory = session_dir(tmp_path / "session_0")
    child = directory / WORK_DIRNAME / "child.pid"
    clock = Clock()

    def sleep(seconds: float) -> None:
        # the budget runs out once the session's child is there, and the grace period at the next look
        for _ in range(3000):
            if child.is_file():
                break
            time.sleep(0.01)
        clock.now += settings.step_wall_seconds

    results = run_sessions(settings, {0: settings.command([f"@{TASK_FNAME}"], gate=GATE)}, {0: directory},
                           agent_dir=tmp_path / "agent", gate=holds_a_block, clock=clock, sleep=sleep)
    assert (results[0].exit_code, results[0].session_id) == (None, "stand-in-session_0")
    gone(int(child.read_text()))


@pytest.mark.parametrize("stream, found", [
    ('{"type": "session", "id": "a"}\n{"type": "turn", "id": "b"}\n', "a"),
    ('{"type": "session", "sessionId": "b"}\n', "b"), ('{"session_id": "c"}\n', "c"),
    ('{"id": "", "sessionId": "", "session_id": "d"}\n', "d"),
    ('{"type": "turn"}\n{"id": "late"}\n', None), ('{"id": 7}\n', None), ("", None), ("not an event\n", None),
    ('["id"]\n', None), ('"id"\n', None), ("7\n", None), ("null\n", None), (b'\xff{"id": "a"}\n', None),
    (None, None),
])
def test_a_session_s_id_is_its_first_event_s_under_any_of_its_three_names(tmp_path, stream, found):
    events = tmp_path / EVENTS_FNAME
    if stream is not None:
        events.write_bytes(stream if isinstance(stream, bytes) else stream.encode("utf-8"))
    assert session_id(events) == found


def test_the_interpreter_root_is_the_installation_a_python_environment_links_to(tmp_path):
    installation = tmp_path.resolve() / "python-3"
    (installation / "bin").mkdir(parents=True)
    (installation / "bin" / "python3.12").write_text("")
    (installation / "bin" / "python3").symlink_to("python3.12")
    environment = tmp_path / "venv"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin" / "python").symlink_to(installation / "bin" / "python3")
    assert interpreter_root(str(environment)) == installation


def test_a_session_s_patch_is_the_file_its_working_directory_holds_or_none(tmp_path):
    directory = session_dir(tmp_path)
    assert patch_of(directory) is None
    (directory / WORK_DIRNAME / SESSION_PATCH).write_bytes(b"Rule 1: \xff")
    assert patch_of(directory) == "Rule 1: \ufffd"


@needs_wrapper
def test_under_the_sandbox_a_session_writes_its_working_and_agent_directories_and_nothing_else(tmp_path):
    root = Path(os.path.realpath(tmp_path))
    directory, agent_dir, outside = session_dir(root / "session_0"), root / "agent", root / "outside"
    work = directory / WORK_DIRNAME
    for made in (agent_dir, outside):
        made.mkdir()
    probed = [str(work), str(agent_dir), str(outside), str(root / "release"), str(root / "venv")]
    settings = session_settings(root, {"probe": probed}, sandbox=True)
    preflight(settings, agent_dir)
    results = run_sessions(settings, {0: settings.command([f"@{TASK_FNAME}"], gate=GATE)}, {0: directory},
                           agent_dir=agent_dir, gate=holds_a_block)
    assert (results[0].exit_code, results[0].checks) == (0, 2), (directory / STDERR_FNAME).read_text()
    [started] = seen(work)
    assert started["cwd"] == str(work) and started["environment"]["HOME"] == str(agent_dir)
    assert started["writable"] == dict(zip(probed, [True, True, False, False, False]))
    assert (agent_dir / "probe").is_file() and not (outside / "probe").exists()
    bound = [work, agent_dir, root / "release", root / "venv", interpreter_root(settings.kernel_venv)]
    assert {"usr", "etc", "dev", "proc", "tmp"} <= set(started["root"]) <= {
        "usr", "etc", "dev", "proc", "tmp", "old", "bin", "sbin", "lib", "lib64", *(path.parts[1] for path in bound)}
    assert rows(directory / EVENTS_FNAME)[-1] == {"type": "gate", "code": 0, "out": ACCEPTED}


# The check before a run


class WrapperRun:
    """`subprocess.run` replaced by a wrapper that exits with `code`; every call is recorded."""

    def __init__(self, code: int, stderr: str = "") -> None:
        self.code, self.stderr = code, stderr
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, command: List[str], **kwargs: Any) -> SimpleNamespace:
        self.calls.append({"command": command, **kwargs})
        return SimpleNamespace(returncode=self.code, stderr=self.stderr)


@pytest.mark.parametrize("sandbox", [False, True])
def test_a_release_without_its_binary_is_refused_before_anything_runs(tmp_path, sandbox):
    settings = dataclasses.replace(session_settings(tmp_path, sandbox=sandbox), dir=str(tmp_path / "venv"))
    wrapper = WrapperRun(0)
    with pytest.raises(PrimeAgentUnavailable, match="prime-agent is not a file: rule_amendment.prime_agent_dir"):
        preflight(settings, tmp_path / "agent", run=wrapper)
    assert not wrapper.calls and not (tmp_path / "agent").exists()


@pytest.mark.parametrize("skill, reason", [(None, "ModuleNotFoundError: No module named 'refine'"),
                                           ("raise ImportError('half installed')", "ImportError: half installed")])
def test_an_interpreter_that_cannot_import_the_refine_skill_is_refused_unless_no_session_refines(tmp_path, skill,
                                                                                               reason):
    """Prime Agent starts without a skill its REPL cannot import, so a session asked to refine keeps nothing."""
    settings = session_settings(tmp_path)
    preflight(settings, tmp_path / "agent")
    [module] = Path(settings.kernel_venv).glob("lib/python*/site-packages/refine/__init__.py")
    module.write_text(skill, encoding="utf-8") if skill else shutil.rmtree(module.parent)
    with pytest.raises(PrimeAgentUnavailable) as refused:
        preflight(settings, tmp_path / "agent")
    message = str(refused.value)
    assert message.startswith(f"{settings.kernel_venv}/bin/python cannot run `import refine` (") and reason in message
    assert message.endswith(f"), and Prime Agent starts without a skill its REPL cannot import: install {settings.dir}"
                            f"/skills/refine into {settings.kernel_venv}, or set rule_amendment.prime_agent_refine=false")
    wrapper = WrapperRun(1)
    preflight(dataclasses.replace(settings, refine=False), tmp_path / "agent", run=wrapper)
    assert not wrapper.calls and REFINE_CHECK == "import refine"


def test_a_check_that_cannot_start_or_does_not_end_is_a_refusal_naming_which(tmp_path):
    settings = session_settings(tmp_path, sandbox=True)
    (Path(settings.kernel_venv) / "bin" / "python").unlink()
    with pytest.raises(PrimeAgentUnavailable) as refused:
        preflight(dataclasses.replace(settings, sandbox=False), tmp_path / "agent")
    assert str(refused.value).startswith(
        "rule_amendment.prime_agent_kernel_venv's interpreter could not be run (FileNotFoundError: ")
    assert isinstance(refused.value.__cause__, FileNotFoundError)

    def hangs(command, **named):
        raise subprocess.TimeoutExpired(command, named["timeout"])

    with pytest.raises(PrimeAgentUnavailable, match=r"^the sandbox wrapper could not be run \(TimeoutExpired: .*60"):
        preflight(dataclasses.replace(settings, refine=False), tmp_path / "agent", run=hangs)


def test_without_the_sandbox_or_refining_the_check_runs_nothing_and_makes_no_directory(tmp_path):
    wrapper = WrapperRun(1)
    preflight(session_settings(tmp_path, refine=False), tmp_path / "agent", run=wrapper)
    assert not wrapper.calls and not (tmp_path / "agent").exists()


def test_with_the_sandbox_the_check_runs_a_command_under_the_wrapper_in_the_agent_directory(tmp_path):
    settings, agent_dir = session_settings(tmp_path, sandbox=True), tmp_path / "run" / "prime_agent"
    wrapper = WrapperRun(0)
    preflight(settings, agent_dir, run=wrapper)
    call, skill = wrapper.calls
    # the skill is imported where a session runs: under the wrapper, with the session's environment
    assert skill["command"] == [str(SANDBOX), f"{settings.kernel_venv}/bin/python", "-I", "-c", "import refine"]
    assert (skill["timeout"], skill["stdin"], skill["env"]) == (PREFLIGHT_SECONDS, subprocess.DEVNULL, call["env"])
    assert agent_dir.is_dir() and call["command"] == [str(SANDBOX), "true"]
    assert (call["timeout"], call["stdin"]) == (PREFLIGHT_SECONDS, subprocess.DEVNULL) and PREFLIGHT_SECONDS == 60
    assert call["env"]["PATH"] == os.environ["PATH"]
    assert sandbox_environment(settings, work=agent_dir, agent_dir=agent_dir).items() <= call["env"].items()
    assert (call["env"]["SANDBOX_RW"], call["env"]["SANDBOX_CWD"]) == (f"{agent_dir}:{agent_dir}", str(agent_dir))


def test_a_wrapper_that_cannot_run_a_command_is_refused_with_its_exit_code_and_the_end_of_what_it_wrote(tmp_path):
    wrapper = WrapperRun(1, "x" * 600 + "unshare: unshare failed: Operation not permitted\n")
    with pytest.raises(PrimeAgentUnavailable) as refused:
        preflight(session_settings(tmp_path, sandbox=True, refine=False), tmp_path / "agent", run=wrapper)
    message = str(refused.value)
    assert message.startswith("the sandbox wrapper cannot run a command here (exit 1): x")
    assert "x" * 500 not in message and "Operation not permitted; rule_amendment.prime_agent_sandbox=false" in message


@needs_wrapper
def test_a_skill_the_interpreter_imports_here_and_not_in_the_sandbox_is_refused(tmp_path):
    """A skill installed as a link to files outside what a session's root holds."""
    settings = session_settings(tmp_path, sandbox=True)
    [skill] = Path(settings.kernel_venv).glob("lib/python*/site-packages/refine")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    skill.rename(outside / "refine")
    (skill.parent / "refine.pth").write_text(f"{outside}\n", encoding="utf-8")
    preflight(dataclasses.replace(settings, sandbox=False), tmp_path / "agent")
    with pytest.raises(PrimeAgentUnavailable, match="(?s)cannot run `import refine` in the sandbox .*No module named"):
        preflight(settings, tmp_path / "agent")


@needs_wrapper
def test_the_check_passes_where_the_wrapper_builds_a_root_and_fails_where_it_is_told_to_start_nowhere(tmp_path,
                                                                                                     monkeypatch):
    settings = session_settings(tmp_path, sandbox=True)
    preflight(settings, tmp_path / "agent")
    monkeypatch.setattr(runner, "sandbox_environment", lambda *given, **named: {"SANDBOX_CWD": "/nowhere"})
    with pytest.raises(PrimeAgentUnavailable, match="exit 1.*/nowhere"):
        preflight(settings, tmp_path / "agent")


def refused_run(out: Path, match: str, **amendment: Any) -> None:
    """`optimize` with `amendment` is refused (`PrimeAgentUnavailable`) without asking either model anything."""
    judge, agent = ScriptedJudge(RuleForgeScript()), ScriptedJudge(RuleForgeScript())
    with pytest.raises(PrimeAgentUnavailable, match=match):
        optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out,
                 config=OptimizeConfig(max_episodes=1, judge_types=PANEL, rule_amendment=RAConfig(**amendment)))
    assert not judge.requests and not agent.requests and not list(out.glob("episode_*"))


def test_a_run_whose_release_holds_no_binary_does_not_start(tmp_path):
    refused_run(tmp_path / "run", "is not a file", **{**prime_keys(tmp_path), "prime_agent_dir": str(tmp_path)})


def test_a_run_whose_sandbox_does_not_hold_does_not_start(tmp_path, monkeypatch):
    monkeypatch.setattr(prime_amender, "preflight", functools.partial(preflight, run=WrapperRun(1, "no namespaces")))
    refused_run(tmp_path / "run", "exit 1.: no namespaces", **prime_keys(tmp_path, sandbox=True, refine=False))
    assert (tmp_path / "run" / PRIME_AGENT_DIRNAME).is_dir()


# The amender


def test_sampling_without_a_trace_path_is_refused_and_starts_nothing(v2_run, tmp_path):
    agent, previous = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path))
    with pytest.raises(ValueError, match="pass trace_path"):
        agent.posterior_sampling(previous)
    assert not (tmp_path / "run").exists() and agent.agent_dir == tmp_path / "run" / PRIME_AGENT_DIRNAME


def test_a_session_inherits_no_variable_named_as_a_credential_and_holds_the_credentials_it_is_given(
        tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "HF_TOKEN", "MY_SECRET", "DB_PASSWORD"):
        monkeypatch.setenv(name, "the trainer's")
    monkeypatch.setenv("KEYBOARD_LAYOUT", "kept")
    settings = session_settings(tmp_path)
    (tmp_path / "agent").mkdir()
    directories = {0: session_dir(tmp_path / "session_0")}
    run_sessions(settings, {0: settings.command([f"@{TASK_FNAME}"], gate=GATE)}, directories,
                 agent_dir=tmp_path / "agent", gate=holds_a_block, credentials={"OPENAI_API_KEY": "the run's token"})
    environment = seen(directories[0] / WORK_DIRNAME)[0]["environment"]
    assert environment["OPENAI_API_KEY"] == "the run's token" and environment["KEYBOARD_LAYOUT"] == "kept"
    assert not {"HF_TOKEN", "MY_SECRET", "DB_PASSWORD"} & set(environment)
    assert "the trainer's" not in environment.values()
    assert runner.inherited({"PATH": "/bin", "X_API_KEY": "k", "wandb_api_key": "k"}) == {"PATH": "/bin"}
    # a relayed provider's key under a name that says nothing of it is kept back too, where the endpoint's is not
    environ = {"PATH": "/bin", "OPENAI_API_KEY": " sk-the-key\n", "COPIED": "Bearer sk-the-key", "NOTE": "sk-other"}
    hosted = dataclasses.replace(settings, sandbox=True, provider="openai", base_url="")
    assert runner.inherited(environ, hosted) == {"PATH": "/bin", "NOTE": "sk-other"}
    assert runner.inherited(environ, settings) == {"PATH": "/bin", "COPIED": "Bearer sk-the-key", "NOTE": "sk-other"}
    assert runner.inherited({"PATH": "/bin"}, hosted) == {"PATH": "/bin"}
    # nor is a variable held back put back under a name the session's environment derives from the trainer's
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-key")
    monkeypatch.setenv("NO_PROXY", "internal,sk-the-key")
    clock = Clock()
    popen = FakePopen([FakeProcess(clock, ends=0.0)])
    (tmp_path / "hosted").mkdir()
    run_sessions(hosted, {0: ["prime-agent"]}, {0: session_dir(tmp_path / "hosted" / "session_0")},
                 agent_dir=tmp_path / "agent", gate=holds_a_block, popen=popen, clock=clock, sleep=clock.sleep)
    started = popen.calls[0]["env"]
    assert "sk-the-key" not in "".join(started.values()) and "localhost" in started["NO_PROXY"]


def test_a_provider_s_sessions_are_given_the_relay_s_address_and_token_and_never_the_key(
        v2_run, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-providers-key")
    monkeypatch.setattr(prime_amender, "preflight", lambda settings, agent_dir: None)
    started = {}

    def sessions(settings, commands, directories, **named):
        started.update(named, token=agent.relay.token)
        return {index: runner.SessionResult(0, 1.0, None, 0) for index in commands}

    monkeypatch.setattr(prime_amender, "run_sessions", sessions)
    agent, previous = amender(v2_run.out, 2, tmp_path, **prime_keys(
        tmp_path, sandbox=True, base_url="", provider="openai", model="gpt-x", refine=False))
    try:
        # no relay until a step runs sessions
        assert agent.relay is None
        agent.agent_dir.mkdir(parents=True)
        elsewhere = tmp_path / "the trainer's own file"
        elsewhere.write_text("kept")
        (agent.agent_dir / "models.json").symlink_to(elsewhere)  # as a session could leave it
        agent.posterior_sampling(previous, trace_path=tmp_path / "run" / "step" / POSTERIOR_SAMPLE_FNAME)
        relay = agent.relay
        # the token is the one the relay answered while the sessions ran, and it answers none now they ended
        assert started["credentials"] == {"OPENAI_API_KEY": started["token"]} and relay.token is None
        first = started["token"]
        models = agent.agent_dir / "models.json"
        assert not models.is_symlink() and elsewhere.read_text() == "kept"
        assert json.loads(models.read_text()) == {"providers": {"openai": {"baseUrl": relay.base_url}}}
        written = "".join(path.read_text(errors="replace") for path in (tmp_path / "run").rglob("*") if path.is_file())
        assert "sk-the-providers-key" not in written
        agent.prepare_agent_dir()
        assert agent.relay is relay
        # the next step's sessions bear another
        agent.posterior_sampling(previous, trace_path=tmp_path / "run" / "next" / POSTERIOR_SAMPLE_FNAME)
        assert started["token"] not in (None, first) and relay.token is None
    finally:
        agent.close()
    assert agent.relay is None
    with pytest.raises(httpx.ConnectError):
        httpx.Client(trust_env=False).post(relay.base_url + "/responses", json={})
    agent.close()
    endpoint, _ = amender(v2_run.out, 2, tmp_path / "other", **prime_keys(tmp_path / "other"))
    endpoint.prepare_agent_dir()
    assert endpoint.relay is None
    started.clear()
    monkeypatch.setattr(prime_amender, "run_sessions", lambda settings, commands, directories, **named: (
        started.update(named) or {index: runner.SessionResult(0, 1.0, None, 0) for index in commands}))
    endpoint.sessions(endpoint.settings, {}, {}, gate=holds_a_block)
    assert "credentials" not in started


def test_a_provider_s_refusal_of_every_further_call_ends_the_run_after_the_step_s_sessions(v2_run, tmp_path,
                                                                                           monkeypatch):
    from ruleforge.core.errors import RuleForgeError
    from ruleforge.judges.batch_api import FATAL_PROVIDER_ERRORS, ProviderRefused

    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-providers-key")
    monkeypatch.setattr(prime_amender, "preflight", lambda settings, agent_dir: None)
    agent, previous = amender(v2_run.out, 2, tmp_path, **prime_keys(
        tmp_path, sandbox=True, base_url="", provider="openai", model="gpt-x", refine=False))
    assert agent.sessions_billed

    def sessions(settings, commands, directories, **named):
        agent.relay.refusal = "the account has no quota left"  # as the relay keeps it of a session's call
        return {index: runner.SessionResult(1, 1.0, None, 0) for index in commands}

    monkeypatch.setattr(prime_amender, "run_sessions", sessions)
    try:
        trace = tmp_path / "run" / "step" / POSTERIOR_SAMPLE_FNAME
        with pytest.raises(ProviderRefused, match="openai refused a Prime Agent session's call to gpt-x: the "
                                                  "account has no quota left") as refused:
            agent.posterior_sampling(previous, trace_path=trace)
        # the step's sessions are traced, with what they used, before the run ends
        [row] = rows(trace)
        assert [session["usage"] for session in row["prime_agent"]["sessions"]] == [NO_USAGE] * len(agent.results)
    finally:
        agent.close()
    assert isinstance(refused.value, FATAL_PROVIDER_ERRORS) and isinstance(refused.value, RuleForgeError)
    assert "sk-the-providers-key" not in str(refused.value)


def test_a_link_a_pipe_or_an_outsize_file_a_session_left_for_its_patch_is_not_read(tmp_path, monkeypatch):
    """A session's code decides what `patch.txt` is: the trainer reads a regular file of the working directory."""
    work = tmp_path / "session_0" / WORK_DIRNAME
    (work / "requests").mkdir(parents=True)
    (work / "responses").mkdir()
    secret = tmp_path / "environ"
    secret.write_text("OPENAI_API_KEY=sk-the-providers-key")
    (work / SESSION_PATCH).symlink_to(secret)
    assert patch_of(tmp_path / "session_0") is None
    (work / SESSION_PATCH).unlink()
    (work / "inside.txt").write_text("a patch")
    (work / SESSION_PATCH).symlink_to(work / "inside.txt")
    assert patch_of(tmp_path / "session_0") is None
    (work / SESSION_PATCH).unlink()
    os.mkfifo(work / SESSION_PATCH)
    assert patch_of(tmp_path / "session_0") is None
    (work / SESSION_PATCH).unlink()
    (work / SESSION_PATCH).mkdir()
    assert patch_of(tmp_path / "session_0") is None
    (work / SESSION_PATCH).rmdir()
    assert patch_of(tmp_path / "session_0") is None
    (work / SESSION_PATCH).write_text("a patch")
    assert patch_of(tmp_path / "session_0") == "a patch"
    monkeypatch.setattr(runner, "SESSION_FILE_BYTES", 6)
    assert patch_of(tmp_path / "session_0") is None
    # a request that is a link is refused unread, and the link is what is removed
    (work / "requests" / "1.patch").symlink_to(secret)
    asked = []
    assert runner.answer_checks(work, lambda patch: asked.append(patch)) == 1
    assert not asked and secret.exists() and not (work / "requests" / "1.patch").is_symlink()
    assert json.loads((work / "responses" / "1.json").read_text()) == {
        "accepted": False, "message": "refused: the patch is no regular file of the working directory"}


def test_the_checks_before_a_run_are_given_no_variable_named_as_a_credential(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-providers-key")
    settings = session_settings(tmp_path, sandbox=True)
    wrapper = WrapperRun(0)
    preflight(settings, tmp_path / "agent", run=wrapper)
    plain = WrapperRun(0)
    preflight(dataclasses.replace(settings, sandbox=False), tmp_path / "agent", run=plain)
    for call in [*wrapper.calls, *plain.calls]:
        assert "OPENAI_API_KEY" not in call["env"] and call["env"]["PATH"] == os.environ["PATH"]
    assert len(wrapper.calls) == 2 and len(plain.calls) == 1


def test_a_provider_s_sessions_do_not_start_without_its_key(v2_run, tmp_path, monkeypatch):
    from ruleforge.optimize.agents.prime.relay import RelayUnavailable

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(prime_amender, "preflight", lambda settings, agent_dir: None)
    with pytest.raises(RelayUnavailable, match="OPENAI_API_KEY is unset"):
        amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path, sandbox=True, base_url="", provider="openai"))


def test_the_agent_directory_s_models_are_the_run_s_each_step_and_settings_it_holds_are_kept(v2_run, tmp_path):
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path))
    assert not agent.sessions_billed
    agent.prepare_agent_dir()  # the directory is made with its files
    assert json.loads((agent.agent_dir / "settings.json").read_text()) == agent.settings.agent_settings()
    (agent.agent_dir / "settings.json").write_text('{"refined": true}')
    (agent.agent_dir / "models.json").write_text('{"providers": {"another": {}}}')
    agent.prepare_agent_dir()
    assert (agent.agent_dir / "settings.json").read_text() == '{"refined": true}'
    assert json.loads((agent.agent_dir / "models.json").read_text()) == agent.settings.models()
    assert sorted(path.name for path in agent.agent_dir.iterdir()) == ["models.json", "settings.json"]


def test_the_hosted_config_is_the_prime_agent_config_with_the_run_s_agent_model_asked_of_its_provider():
    def composed(task: str) -> Dict[str, Any]:
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
                return OmegaConf.to_container(compose(config_name="config", overrides=[
                    f"task=modelspec/{task}", "model@judge_model=gpt-6-luna", "model@agent_model=gpt-6-luna",
                    "++rule_amendment.prime_agent_dir=/release", "++rule_amendment.prime_agent_kernel_venv=/venv"]),
                    resolve=True)
        finally:
            GlobalHydra.instance().clear()

    served, hosted = composed("openai_inconsistency_v2_prime_agent"), composed(
        "openai_inconsistency_v2_prime_agent_hosted")
    changed = {"prime_agent_provider": "openai", "prime_agent_base_url": "", "prime_agent_model": "gpt-6-luna",
               "prime_agent_thinking": "medium"}
    assert hosted["rule_amendment"] == {**served["rule_amendment"], **changed}
    assert hosted["task_name"] == "openai_inconsistency_v2_prime_agent_hosted"
    assert {key: value for key, value in hosted.items() if key not in ("rule_amendment", "task_name")} == {
        key: value for key, value in served.items() if key not in ("rule_amendment", "task_name")}
    settings = PrimeAgentSettings.from_config(hosted["rule_amendment"])
    assert not settings.served_here and (settings.model, settings.thinking, settings.sandbox) == (
        "gpt-6-luna", "medium", True)


@pytest.mark.parametrize("patch, refusal", [
    ("Rule 1: no block", NO_BLOCK),
    ("<<<<<<< SEARCH\nRule 9: absent\n=======\nRule 9: x\n>>>>>>> REPLACE", "Search text not found"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 1: Be twice.\n>>>>>>> REPLACE", "Rule 1"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 2: Be brief.\n>>>>>>> REPLACE", "the patch changes no rule"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 2: Be briefer.\n>>>>>>> REPLACE", None),
])
def test_a_patch_must_pass_the_checks_the_repl_amender_s_check_patch_runs(v2_run, tmp_path, monkeypatch, patch,
                                                                         refusal):
    agent, _ = amender(v2_run.out, 1, tmp_path, **prime_keys(tmp_path))
    found = agent.gate(RULES_TEXT)(patch)
    assert found == refusal if refusal is None else refusal in found
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
    repl = RLMRuleAmendment(agent.task_spec, agent.task_spec.ra_cfg, None, weights=FEEDBACK)
    assert repl.gate(RULES_TEXT)(patch) == found


@pytest.fixture(scope="module")
def sampled(v2_run, tmp_path_factory):
    """One sampling step of three stand-in sessions before a run's second episode: the first writes an accepted patch,
    the second a refused one and the third none."""
    root = tmp_path_factory.mktemp("sampled")
    agent, previous = amender(v2_run.out, 2, root, best_of_n=3,
                              **prime_keys(root, {"session_1": "refuse", "session_2": "silent"}))
    trace = root / "rule_amendment" / POSTERIOR_SAMPLING_TRACE_FNAME
    patches = agent.posterior_sampling(previous, trace_path=trace)
    fields = agent.task_spec.task.scenario_fields
    context = build_context(agent.full_history, previous, FEEDBACK, fields)
    task = task_text(FEEDBACK, agent.task_spec.get_ra_environment_description(FEEDBACK),
                     build_rule_set_string_from_file(previous), agent.prior,
                     summary(context, agent.full_history, FEEDBACK))
    return SimpleNamespace(agent=agent, patches=patches, trace=trace, context=context, task=task,
                           sessions=trace.parent / PRIME_AGENT_DIRNAME)


def test_each_session_is_given_the_same_task_and_the_repl_amender_s_evidence(sampled):
    assert sorted(path.name for path in sampled.sessions.iterdir()) == ["session_0", "session_1", "session_2"]
    assert sampled.agent.directories == {index: sampled.sessions / f"session_{index}" for index in range(3)}
    assert set(sampled.context) == {"rules", "history", "candidates", "scenarios", "intent_rubric"}
    assert len(sampled.context["history"]) == 2 and len(sampled.agent.full_history) == 2
    # every trajectory keeps its per-scenario readings; the plain history keeps the last one's
    assert all("per_scenario" in trajectory["inconsistency"] for trajectory in sampled.agent.full_history)
    assert "per_scenario" not in sampled.agent.history[0]["inconsistency"]
    command = sampled.agent.settings.command(["@task.md"], gate="python3 check_patch.py patch.txt")
    for index in range(3):
        work = sampled.sessions / f"session_{index}" / WORK_DIRNAME
        assert (work / TASK_FNAME).read_text(encoding="utf-8") == sampled.task
        held = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in (work / DATA_DIRNAME).iterdir()}
        assert held == json.loads(json.dumps(sampled.context))
        assert seen(work)[0]["argv"] == command[1:]


def test_an_accepted_patch_is_returned_and_a_refused_or_missing_one_is_unfinished_with_the_reason(sampled):
    rule = sampled.context["rules"]["Rule 1"]
    assert sampled.patches == [
        f"<<<<<<< SEARCH\nRule 1: {rule}\n=======\nRule 1: {rule} {CLARIFIED}\n>>>>>>> REPLACE", "no block", ""]
    unfinished = sampled.agent.unfinished_samples
    assert sorted(unfinished) == [1, 2] and unfinished[2] == "ended without an accepted patch: wrote no patch"
    assert unfinished[1].startswith(f"ended without an accepted patch: {NO_BLOCK}")


def test_the_sampling_trace_holds_the_task_the_patches_and_how_each_session_ended(sampled):
    [row] = rows(sampled.trace)
    assert set(row) == {"call", "prompt", "result", "unfinished", "prime_agent"}
    assert row["call"] == "posterior_sampling"
    assert row["prompt"] == {"system_prompt": "", "user_prompt": sampled.task} and row["result"] == sampled.patches
    assert row["unfinished"] == {str(index): reason for index, reason in sampled.agent.unfinished_samples.items()}
    assert set(row["prime_agent"]) == {"settings", "command", "sessions"}
    assert row["prime_agent"]["settings"] == sampled.agent.settings.record()
    assert row["prime_agent"]["command"] == sampled.agent.settings.command(["@task.md"], gate=GATE)
    assert [{key: value for key, value in session.items() if key not in ("wall_s", "usage")}
            for session in row["prime_agent"]["sessions"]] == [
        {"index": 0, "exit_code": 0, "session_id": "stand-in-session_0", "checks": 2},
        {"index": 1, "exit_code": 1, "session_id": "stand-in-session_1", "checks": 1},
        {"index": 2, "exit_code": 3, "session_id": None, "checks": 0}]
    assert [session["wall_s"] for session in row["prime_agent"]["sessions"]] == [
        round(sampled.agent.results[index].wall_s, 3) for index in range(3)]


def test_sampling_writes_the_run_s_agent_directory_which_every_session_is_given(sampled):
    agent_dir = sampled.agent.agent_dir
    assert agent_dir.name == "prime_agent" and agent_dir.parent.name == "run"
    assert json.loads((agent_dir / "models.json").read_text()) == sampled.agent.settings.models()
    assert json.loads((agent_dir / "settings.json").read_text()) == sampled.agent.settings.agent_settings()
    for index in range(3):
        environment = seen(sampled.sessions / f"session_{index}" / WORK_DIRNAME)[0]["environment"]
        assert environment["PRIME_AGENT_CODING_AGENT_DIR"] == environment["HOME"] == str(agent_dir)


def test_a_screened_step_s_task_says_what_a_screened_candidate_holds_and_a_killed_session_is_unfinished(
        v2_run, tmp_path, monkeypatch):
    monkeypatch.setattr(prime_amender, "run_sessions", lambda settings, commands, directories, **given: {
        index: SessionResult(None, 1.23456, None) for index in commands})
    tasks = []
    for name, screen in (("plain", {}), ("screened", {"screen_size": 2})):
        agent, previous = amender(v2_run.out, 2, tmp_path / name, **prime_keys(tmp_path / name), **screen)
        trace = tmp_path / name / "rule_amendment" / POSTERIOR_SAMPLING_TRACE_FNAME
        assert agent.posterior_sampling(previous, trace_path=trace) == ["", ""]
        assert agent.unfinished_samples == {index: "ended without an accepted patch: wrote no patch"
                                            for index in (0, 1)}
        [row] = rows(trace)
        assert row["prime_agent"]["sessions"][0] == {"index": 0, "exit_code": None, "wall_s": 1.235,
                                                     "session_id": None, "checks": 0, "usage": NO_USAGE}
        tasks.append(row["prompt"]["user_prompt"])
    assert _SCREENED not in tasks[0] and tasks[1] == tasks[0].replace(
        _variables(FEEDBACK), _variables(FEEDBACK, True)) != tasks[0]


def test_the_update_resumes_each_session_that_has_an_id_with_its_outcome_and_the_refine_prompt(v2_run, tmp_path,
                                                                                               caplog):
    ra_dir = tmp_path / "rule_amendment"
    shutil.copytree(v2_run.out / "episode_1" / "rule_amendment", ra_dir)
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path, {"check_on_resume": True}))
    agent.directories = {index: ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}" for index in range(4)}
    for directory in agent.directories.values():
        write_workspace(directory / WORK_DIRNAME, "TASK", {})
        (directory / WORK_DIRNAME / SESSION_PATCH).write_text("<<<<<<< SEARCH")
    # the copied episode scored candidates 0 and 1 and kept one; it holds no candidate 3
    agent.results = {0: SessionResult(0, 1.0, "first"), 1: SessionResult(1, 1.0, "second"),
                     2: SessionResult(3, 1.0, None), 3: SessionResult(None, 1.0, "fourth")}
    prior = agent.prior
    assert agent.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME) == prior == agent.prior

    context = build_context(agent.full_history, ra_dir / OPTIMAL_RULE_SET_FNAME, FEEDBACK,
                            agent.task_spec.task.scenario_fields)
    candidates = {row["index"]: row for row in context["candidates"]}
    kept = json.loads((ra_dir / REWARD_OPTIMAL_FNAME).read_text())["optimal_rule_set_index"]
    assert kept in (0, 1) and candidates[kept]["chosen"]
    told = {kept: f"Its total reward is {candidates[kept]['reward']['effective']}, and the episode kept it.",
            1 - kept: f"Its total reward is {candidates[1 - kept]['reward']['effective']}.", 3: "It was not scored."}
    runs = {}
    for index, line in sorted(told.items()):
        work = agent.directories[index] / WORK_DIRNAME
        assert (work / OUTCOME_FNAME).read_text(encoding="utf-8") == outcome_text(index, line,
                                                                                   candidates_summary(context))
        # the evidence as scored, beside the session's own, which is as it was written
        assert {path.stem: json.loads(path.read_text()) for path in (work / OUTCOME_DATA_DIRNAME).iterdir()} == context
        assert list((work / DATA_DIRNAME).iterdir()) == []
        refining = ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}_refine"
        assert sorted(path.name for path in refining.iterdir()) == sorted([EVENTS_FNAME, STDERR_FNAME])
        [runs[index]] = seen(work)
        identifier = agent.results[index].session_id
        assert runs[index]["argv"] == agent.settings.command(["@outcome.md", "/refine --global"],
                                                             resume=identifier)[1:]
        assert runs[index]["cwd"] == os.path.realpath(work)
        assert rows(refining / EVENTS_FNAME) == [
            {"type": "session", "id": f"stand-in-session_{index}"},
            {"type": "gate", "code": 1, "out": "refused: the episode is over"},
            {"type": "refine_complete", "resumed": identifier, "result": REFINED}]
        assert (refining / STDERR_FNAME).read_text() == ""
    assert (OUTCOME_FNAME, REFINE) == ("outcome.md", "/refine --global")
    assert runs[0]["ended"] <= runs[1]["started"] and runs[1]["ended"] <= runs[3]["started"]
    assert not (agent.directories[2] / WORK_DIRNAME / OUTCOME_FNAME).exists()
    assert not (ra_dir / PRIME_AGENT_DIRNAME / "session_2_refine").exists()
    [row] = rows(ra_dir / PRIOR_TRACE_FNAME)
    assert set(row) == {"call", "result", "prime_agent"} and row["call"] == "posterior_update"
    assert row["result"] == [prior] and set(row["prime_agent"]) == {"refined"}
    refined = row["prime_agent"]["refined"]
    assert refined.pop(2) == {"index": 2, "skipped": "its run named no session to resume"}
    assert [(entry["index"], entry["exit_code"], entry["completed"]) for entry in refined] == [
        (0, 0, True), (1, 0, True), (3, 0, True)]
    assert all(set(entry) == {"index", "exit_code", "wall_s", "completed", "scope", "applied_edits", "usage"}
               and 0 < entry["wall_s"] < 60 and (entry["scope"], entry["applied_edits"]) == ("global", 1)
               for entry in refined)
    assert "Prime Agent refining: 3 of 4 sessions refined what Prime Agent keeps" in caplog.text


def test_a_session_is_resumed_from_the_directory_it_ran_in_under_that_directory_s_own_path(tmp_path):
    """Prime Agent refuses a session resumed from another path, a link to its directory too."""
    settings = session_settings(tmp_path)
    directory, agent_dir = session_dir(tmp_path / "session_0"), tmp_path / "agent"
    agent_dir.mkdir()
    work = directory / WORK_DIRNAME
    [ran] = run_sessions(settings, {0: settings.command([f"@{TASK_FNAME}"], gate=GATE)}, {0: directory},
                         agent_dir=agent_dir, gate=holds_a_block).values()
    resume = settings.command(["@outcome.md", REFINE], resume=ran.session_id)
    linked = tmp_path / "linked"
    (linked / "inner").mkdir(parents=True)
    (linked / "inner" / WORK_DIRNAME).symlink_to(work, target_is_directory=True)

    def resumed(directory, **named):
        environment = {**os.environ, "PWD": str(named.get("work_directories", {0: directory / WORK_DIRNAME})[0])}
        with pytest.MonkeyPatch.context() as patch:
            for key, value in environment.items():
                patch.setenv(key, value)
            [ended] = run_sessions(settings, {0: resume}, {0: directory}, agent_dir=agent_dir,
                                   gate=lambda patch: "over", **named).values()
        return ended.exit_code, (directory / STDERR_FNAME).read_text(encoding="utf-8")

    code, error = resumed(linked / "inner")
    assert code == 1 and f"belongs to a different project ({work})" in error
    streams = tmp_path / "session_0_refine"
    streams.mkdir()
    assert resumed(streams, work_directories={0: work}) == (0, "")
    assert rows(streams / EVENTS_FNAME)[-1] == {"type": "refine_complete", "resumed": ran.session_id,
                                                "result": REFINED}


def test_a_refining_session_has_its_share_of_what_is_left_of_one_budget_and_one_left_none_is_not_resumed(
        v2_run, tmp_path, monkeypatch, caplog):
    """The step's budget is for all of an episode's refining, and no session can spend a later one's share of it."""
    ra_dir = tmp_path / "rule_amendment"
    shutil.copytree(v2_run.out / "episode_1" / "rule_amendment", ra_dir)
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path, step_wall_seconds=100))
    agent.directories = {index: ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}" for index in range(3)}
    for directory in agent.directories.values():
        write_workspace(directory / WORK_DIRNAME, "TASK", {})
    agent.results = {index: SessionResult(0, 1.0, f"id-{index}") for index in range(3)}
    clock = SimpleNamespace(now=0.0)
    budgets: List[float] = []

    def sessions(settings, commands, directories, **named):
        budgets.append(settings.step_wall_seconds)
        clock.now += 60.0
        return {index: SessionResult(0, 60.0, None) for index in commands}

    monkeypatch.setattr(prime_amender, "run_sessions", sessions)
    monkeypatch.setattr(prime_amender.time, "monotonic", lambda: clock.now)
    agent.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME)
    assert budgets == [100 / 3, 20.0] and agent.settings.step_wall_seconds == 100
    [row] = rows(ra_dir / PRIOR_TRACE_FNAME)
    # the stand-in for the sessions wrote no stream: neither is known to have refined
    assert row["prime_agent"]["refined"] == [{"index": 0, "exit_code": 0, "wall_s": 60.0, **UNREFINED},
                                            {"index": 1, "exit_code": 0, "wall_s": 60.0, **UNREFINED},
                                            {"index": 2, "skipped": "the step's wall budget was spent"}]
    [warned] = [record for record in caplog.records if "Prime Agent refining" in record.message]
    assert warned.levelname == "WARNING" and "0 of 3 sessions refined" in warned.message
    assert not (ra_dir / PRIME_AGENT_DIRNAME / "session_2_refine").exists()


def test_a_resumed_session_that_ends_without_refining_is_recorded_as_not_having(v2_run, tmp_path, caplog):
    """Prime Agent exits with 0 when the model answers and refines nothing: only its stream tells the two apart."""
    ra_dir = tmp_path / "rule_amendment"
    shutil.copytree(v2_run.out / "episode_1" / "rule_amendment", ra_dir)
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path, {"refine": "declined"}))
    agent.directories = {0: ra_dir / PRIME_AGENT_DIRNAME / "session_0"}
    write_workspace(agent.directories[0] / WORK_DIRNAME, "TASK", {})
    agent.results = {0: SessionResult(0, 1.0, "first")}
    agent.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME)
    [row] = rows(ra_dir / PRIOR_TRACE_FNAME)
    [entry] = row["prime_agent"]["refined"]
    assert entry == {"index": 0, "exit_code": 0, "wall_s": entry["wall_s"], **UNREFINED}
    assert rows(ra_dir / PRIME_AGENT_DIRNAME / "session_0_refine" / EVENTS_FNAME) == [
        {"type": "session", "id": "stand-in-session_0"}]
    [warned] = [record for record in caplog.records if "Prime Agent refining" in record.message]
    assert warned.levelname == "WARNING" and "0 of 1 sessions refined" in warned.message


def test_an_update_a_session_s_launch_stops_still_records_every_session(v2_run, tmp_path, monkeypatch):
    ra_dir = tmp_path / "rule_amendment"
    shutil.copytree(v2_run.out / "episode_1" / "rule_amendment", ra_dir)
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path))
    agent.directories = {index: ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}" for index in range(3)}
    for directory in agent.directories.values():
        write_workspace(directory / WORK_DIRNAME, "TASK", {})
    agent.results = {index: SessionResult(0, 1.0, f"id-{index}") for index in range(3)}

    def sessions(settings, commands, directories, **named):
        if 1 in commands:
            raise OSError("no more processes")
        return {index: SessionResult(0, 2.0, None) for index in commands}

    monkeypatch.setattr(prime_amender, "run_sessions", sessions)
    with pytest.raises(OSError, match="no more processes"):
        agent.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME)
    [row] = rows(ra_dir / PRIOR_TRACE_FNAME)
    stopped = "the update stopped before its refining run ended"
    assert row["prime_agent"]["refined"] == [{"index": 0, "exit_code": 0, "wall_s": 2.0, **UNREFINED},
                                            {"index": 1, "skipped": stopped}, {"index": 2, "skipped": stopped}]


def test_a_refining_stream_s_last_completion_says_what_scope_was_refined_and_how_many_edits_were_applied(tmp_path):
    events = tmp_path / EVENTS_FNAME
    assert last_event(events, REFINED_EVENT) is None and refinement(events) == NOT_REFINED
    events.write_text('not json\n["refine_complete"]\n{"type": "agent_end"}\n', encoding="utf-8")
    assert refinement(events) == NOT_REFINED and last_event(events, "agent_end") == {"type": "agent_end"}
    # a completion that names no result, or one that is no object, applied nothing
    for result, scope in (({}, None), ({"result": "done"}, None),
                          ({"result": {"scope": "local", "appliedEdits": "none"}}, "local")):
        with events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "refine_complete", **result}) + "\n")
        assert refinement(events) == {"completed": True, "scope": scope, "applied_edits": 0}
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "refine_complete", "result": {
            "scope": "global", "appliedEdits": [{"applied": True}, {"applied": False}, "x", {"applied": True}]}}) + "\n")
    assert refinement(events) == {"completed": True, "scope": "global", "applied_edits": 2}
    assert REFINED_EVENT == "refine_complete"


@pytest.mark.parametrize("refine, traced", [(False, True), (True, False)])
def test_the_update_runs_nothing_with_refining_off_or_without_a_trace_path(v2_run, tmp_path, monkeypatch, refine,
                                                                          traced):
    monkeypatch.setattr(prime_amender, "run_sessions", lambda *given, **named: pytest.fail("a session was started"))
    agent, _ = amender(v2_run.out, 2, tmp_path, **prime_keys(tmp_path, refine=refine))
    agent.results = {0: SessionResult(0, 1.0, "first")}
    agent.directories = {0: tmp_path / "rule_amendment" / PRIME_AGENT_DIRNAME / "session_0"}
    trace = tmp_path / "rule_amendment" / PRIOR_TRACE_FNAME
    prior = agent.prior
    assert agent.posterior_update(trace_path=trace if traced else None) == prior == agent.prior
    assert not (tmp_path / "rule_amendment").exists()


# A scripted run with the Prime Agent amender


@pytest.fixture(scope="module")
def prime_run(tmp_path_factory):
    """A scripted two-episode run whose candidates three stand-in sessions write: the first two write an accepted
    patch, each clarifying a rule of its own, and the third a refused one."""
    root = tmp_path_factory.mktemp("prime")
    judge, agent = run(root / "run", best_of_n=3, **prime_keys(root, {"session_2": "refuse"}))
    return SimpleNamespace(out=root / "run", root=root, judge=judge, agent=agent)


def test_a_run_with_the_prime_agent_amender_scores_its_sessions_patches_and_traces_each_step(prime_run):
    out = prime_run.out
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text())["config"]["rule_amendment"]
    assert record["prime_agent"] is True and set(PRIME_AGENT_KEYS) <= set(record)
    assert (record["prime_agent_dir"], record["prime_agent_model"]) == (str(prime_run.root / "release"), MODEL)
    settings = PrimeAgentSettings.from_config(record)
    # how the run ended, for a reader of its directory
    assert json.loads((out / RUN_RECORD_DIR / RUN_END_FNAME).read_text()) == {
        "last_episode": 2, "stopped_by": ["max_episodes"], "unopposed_episodes": []}
    # the trainer's two files, and what the stand-in keeps of each session's directory
    assert sorted(path.name for path in (out / PRIME_AGENT_DIRNAME).iterdir()) == ["models.json", "projects",
                                                                                   "settings.json"]
    assert json.loads((out / PRIME_AGENT_DIRNAME / "models.json").read_text()) == settings.models()
    assert json.loads((out / PRIME_AGENT_DIRNAME / "settings.json").read_text()) == settings.agent_settings()
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        [row] = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
        assert set(row) == {"call", "prompt", "result", "unfinished", "prime_agent"}
        assert list(row["unfinished"]) == ["2"] and NO_BLOCK in row["unfinished"]["2"]
        assert [(session["exit_code"], session["checks"], session["session_id"])
                for session in row["prime_agent"]["sessions"]] == [
            (0, 2, "stand-in-session_0"), (0, 2, "stand-in-session_1"), (1, 1, "stand-in-session_2")]
        assert row["prime_agent"]["settings"] == settings.record()
        rewards = json.loads((ra_dir / REWARD_ALL_FNAME).read_text())
        assert set(rewards) == {"0", "1", "-1"}
        for index, rule in ((0, "Rule 1"), (1, "Rule 2")):
            sample = ra_dir / f"sample_{index}"
            assert (sample / PATCH_FNAME).read_text() == row["result"][index]
            patched = {found["id"]: found["rule"] for found in rows(sample / POSTERIOR_SAMPLE_FNAME)}
            assert patched[rule].endswith(f" {CLARIFIED}")
            assert not (sample / PATCH_ERROR_FNAME).exists()
        refused = (ra_dir / "sample_2" / PATCH_ERROR_FNAME).read_text()
        assert "ended without an accepted patch" in refused and NO_BLOCK in refused
        assert not (ra_dir / "sample_2" / POSTERIOR_SAMPLE_FNAME).exists()
        for index in range(3):
            session = ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}"
            assert rows(session / EVENTS_FNAME)[0] == {"type": "session", "id": f"stand-in-session_{index}"}
            assert (session / STDERR_FNAME).is_file()
            assert seen(session / WORK_DIRNAME)[0]["environment"]["HOME"] == str(out / PRIME_AGENT_DIRNAME)


def test_the_second_episode_s_sessions_see_the_first_episode_s_candidates_and_both_trajectories(prime_run):
    first, second = (prime_run.out / f"episode_{episode}" / "rule_amendment" for episode in (1, 2))
    held = {}
    for index in range(3):
        data = second / PRIME_AGENT_DIRNAME / f"session_{index}" / WORK_DIRNAME / DATA_DIRNAME
        assert sorted(path.name for path in data.iterdir()) == [
            "candidates.json", "history.json", "intent_rubric.json", "rules.json", "scenarios.json"]
        held[index] = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in data.iterdir()}
    assert held[0] == held[1] == held[2]
    candidates = {row["index"]: row for row in held[0]["candidates"]}
    rewards = json.loads((first / REWARD_ALL_FNAME).read_text())
    kept = json.loads((first / REWARD_OPTIMAL_FNAME).read_text())["optimal_rule_set_index"]
    assert sorted(candidates) == [-1, 0, 1, 2] and [index for index, row in candidates.items() if row["chosen"]] == [
        kept]
    for index in range(3):
        assert candidates[index]["patch"] == (first / f"sample_{index}" / PATCH_FNAME).read_text()
    for index in (0, 1, -1):
        assert candidates[index]["reward"]["effective"] == rewards[str(index)]["effective_reward"]
    assert not candidates[2]["scored"] and "ended without an accepted patch" in candidates[2]["patch_error"]
    assert held[0]["rules"] == {row["id"]: row["rule"] for row in rows(first / OPTIMAL_RULE_SET_FNAME)}
    assert [row["index"] for row in held[0]["history"]] == [0, 1] and held[0]["history"][1]["ruleset"] == held[0][
        "rules"]
    earlier = first / PRIME_AGENT_DIRNAME / "session_0" / WORK_DIRNAME / DATA_DIRNAME
    assert len(json.loads((earlier / "history.json").read_text())) == 1
    assert [row["index"] for row in json.loads((earlier / "candidates.json").read_text())] == [0]


def test_after_an_episode_s_scoring_each_session_is_told_its_outcome_and_the_prior_is_never_rewritten(prime_run):
    task_spec, weights = recorded_weights(prime_run.out)
    for episode in (1, 2):
        ra_dir = prime_run.out / f"episode_{episode}" / "rule_amendment"
        rewards = json.loads((ra_dir / REWARD_ALL_FNAME).read_text())
        kept = json.loads((ra_dir / REWARD_OPTIMAL_FNAME).read_text())["optimal_rule_set_index"]
        told = {index: f"Its total reward is {rewards[str(index)]['effective_reward']}"
                       f"{', and the episode kept it' if index == kept else ''}." for index in (0, 1)}
        told[2] = "It was not scored."
        assert kept in (0, 1)
        for index, line in told.items():
            session = ra_dir / PRIME_AGENT_DIRNAME / f"session_{index}"
            outcome = (session / WORK_DIRNAME / OUTCOME_FNAME).read_text(encoding="utf-8")
            assert outcome.startswith(f"# The Episode's Outcome\nYour patch was candidate {index}. {line}\n\n")
            assert f"Candidate {kept}: total reward {rewards[str(kept)]['effective_reward']} (kept)\n" in outcome
            assert "Candidate 2: not scored: its patch ended without an accepted patch" in outcome
            resumed = seen(session / WORK_DIRNAME)[1]["argv"]
            assert resumed[resumed.index("--resume"):] == ["--resume", f"stand-in-session_{index}", "-p",
                                                           "@outcome.md", "/refine --global"]
            assert rows(session.with_name(f"session_{index}_refine") / EVENTS_FNAME)[-1] == {
                "type": "refine_complete", "resumed": f"stand-in-session_{index}", "result": REFINED}
        [row] = rows(ra_dir / PRIOR_TRACE_FNAME)
        assert [(entry["index"], entry["exit_code"], entry["completed"], entry["scope"], entry["applied_edits"])
                for entry in row["prime_agent"]["refined"]] == [(index, 0, True, "global", 1) for index in range(3)]
        assert row["result"] == [task_spec.get_ra_prior(weights)]
        assert rows(ra_dir / PRIOR_FNAME) == [{"prior": task_spec.get_ra_prior(weights)}]
    # the candidates are the endpoint's model's: the run's agent is asked for scenarios alone
    assert {RuleForgeScript.kind(request["system_prompt"]) for request in prime_run.agent.requests} == {
        "sg_sample", "sg_update"}
