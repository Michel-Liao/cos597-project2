from __future__ import annotations

import json
import runpy
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

import ruleforge.optimize  # noqa: F401 -- imported (subclassing ModelBackend) before a test stubs the program's backend
from ruleforge.launch.cli import main
from ruleforge.optimize.config import PAPER_JUDGE_TYPES
from tests.conftest import requires_git_worktree
from tests.support.scripted import RuleForgeScript, scripted_backend

REPO = Path(__file__).resolve().parents[1]
#: The jobs' program (``python -m PROGRAM``).
PROGRAM = "ruleforge.launch.programs.optimize"
pytestmark = requires_git_worktree
#: The paper's run: the ten-seed spec's run_name has no default.
PAPER = ("--var", "run_name=openai_10seed")


@pytest.fixture(autouse=True)
def _cluster(monkeypatch):
    """The cluster the launcher config reads from the environment (L1b)."""
    monkeypatch.setenv("RULEFORGE_SLURM_PARTITION", "gpu")
    monkeypatch.setenv("RULEFORGE_SLURM_ACCOUNT", "myaccount")


def _rendered(capsys, spec: str, *argv: str) -> dict:
    """The spec's dry run, as JSON: the launch id and every job with its SLURM request."""
    assert main(["job", "--spec", spec, "--dry-run", "--json", "--allow-dirty", *argv], repo=REPO) == 0
    return json.loads(capsys.readouterr().out)


def test_the_task_and_the_seeds_are_the_command_line_s_to_change(capsys):
    printed = _rendered(capsys, "ruleforge_modelspec", "--var", "task=modelspec/added", "--var", "run_name=added",
                        "--axis", "judge_model.seed=11..12")
    assert all(job["argv"][:3] == ["python", "-m", PROGRAM] and job["workdir"] == "." for job in printed["jobs"])
    assert [job["argv"][3:5] + job["argv"][-1:] for job in printed["jobs"]] == [
        ["task=modelspec/added", "run_name=added", "judge_model.seed=11"],
        ["task=modelspec/added", "run_name=added", "judge_model.seed=12"]]
    assert main(["job", "--spec", "ruleforge_modelspec", "--var", "task=modelspec/added", "--dry-run",
                 "--allow-dirty"], repo=REPO) == 2
    assert "needs --var for run_name" in capsys.readouterr().err


@pytest.mark.parametrize(("spec", "extra"), [("ruleforge_modelspec", ("--var", "run_name=r")), ("ruleforge_smoke", ())])
def test_the_sweep_s_prompt_is_a_launch_variable(capsys, spec, extra):
    default = _rendered(capsys, spec, *extra)["jobs"][0]["argv"]
    assert "eval_cfg.reasoning_prompt_style=naive" in default
    chosen = _rendered(capsys, spec, *extra, "--var", "prompt=naive-rules-above")["jobs"][0]["argv"]
    assert "eval_cfg.reasoning_prompt_style=naive-rules-above" in chosen
    assert len(chosen) == len(default)


#: Each seed's last-episode effective reward in the fake sweep: seed 7 wins.
REWARDS = {seed: 0.5 + (0.3 if seed == 7 else 0.01 * seed) for seed in range(0, 11)}


def _episodes(directory: Path, seed: int) -> None:
    """What the trainer writes of each episode that `ruleforge optimize select` reads (three episodes a seed)."""
    for episode in range(3):
        amendment = directory / f"episode_{episode}" / "rule_amendment"
        amendment.mkdir(parents=True)
        effective = REWARDS[seed] - 0.1 * (2 - episode)
        reward = {"effective_reward": effective, "entropy_reward": effective + 0.05, "regularization_penalty": 0.05,
                  "penalty_breakdown": {"intent": {"value": 0.05}}}
        (amendment / "reward_optimal.jsonl").write_text(json.dumps({"reward": reward}) + "\n", encoding="utf-8")
        (amendment / "optimal_rule_set.jsonl").write_text(json.dumps({"id": "Rule 1", "rule": f"r{seed}"}) + "\n",
                                                          encoding="utf-8")


def _run_optimize(overrides: list[str], monkeypatch, fail: str | None = None, script=None) -> list[dict]:
    """The optimizer's program with ``overrides``, as the job runs it, with backends scripted and the trainer stubbed."""
    runs: list[dict] = []

    def failing(where: str) -> None:
        if fail == where:
            raise RuntimeError(f"{where} failed")

    def backend(model_cfg):
        failing("engine")
        return scripted_backend(model_cfg, script or (lambda system_prompt, user_prompt: ""))

    class Trainer:
        def __init__(self, cfg, **injected):
            failing("trainer")
            self.cfg = cfg

        def train(self):
            failing("train")
            runs[-1]["output_dir"] = HydraConfig.get().runtime.output_dir
            _episodes(Path(runs[-1]["output_dir"]), self.cfg.judge_model.seed)

    class Run:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda **kwargs: failing("wandb") or runs.append(kwargs) or Run()
    fake_wandb.log = lambda metrics, step: runs[-1].setdefault("logged", []).append(step)
    fake_wandb.Settings = dict
    fake_trainer = types.ModuleType("ruleforge.optimize.trainer")
    fake_trainer.RuleAmendmentTrainer = Trainer
    fake_trainer.check_run_inputs = lambda config, rules: None  # the stubbed trainer reads no ruleset
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    if script is None:
        monkeypatch.setitem(sys.modules, "ruleforge.optimize.trainer", fake_trainer)
    monkeypatch.setattr("ruleforge.judges.backend.ModelBackend", backend)  # the program imports it from there
    monkeypatch.setattr(sys, "argv", ["optimize.py", *overrides, "hydra/job_logging=none", "hydra/hydra_logging=none"])
    monkeypatch.setattr(HydraConfig.instance(), "cfg", HydraConfig.instance().cfg)  # the run sets it: unset it after
    monkeypatch.setattr("ruleforge.launch.programs.check_top", Path.cwd)
    GlobalHydra.instance().clear()
    try:
        runpy.run_module(PROGRAM, run_name="__main__")
    finally:
        GlobalHydra.instance().clear()
    return runs


def test_the_seeds_land_where_optimize_select_finds_them_and_the_best_is_picked(capsys, monkeypatch, tmp_path):
    """Every seed of the paper's spec through the program, then ``ruleforge optimize select`` over the sweep."""
    printed = _rendered(capsys, "ruleforge_modelspec", *PAPER)
    launch_id = printed["launch_id"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", "/models")
    monkeypatch.setenv("WANDB_GROUP_TIMESTAMP", launch_id)
    sweep = tmp_path / "experiments" / "results" / "sweep" / "modelspec" / "openai" / launch_id
    for member, job in enumerate(printed["jobs"]):
        [run] = _run_optimize(job["argv"][3:], monkeypatch)
        # W&B: one group for the launch, each run named by its member as the multirun named it by its job.
        assert (run["name"], run["group"], run["job_type"]) == (
            f"openai_10seed-{member}", f"{launch_id}-openai_10seed", "optimize")
        assert Path(run["output_dir"]) == sweep / str(member)
        saved = yaml.safe_load((sweep / str(member) / ".hydra" / "config.yaml").read_text(encoding="utf-8"))
        assert saved["judge_model"]["seed"] == member + 1 and saved["judge_model"]["model_name"] == "gemma-4-31B-it"
    capsys.readouterr()
    result = subprocess.run([sys.executable, "-m", "ruleforge", "optimize", "select", "--sweep-dir", str(sweep)],
                            capture_output=True, text=True, check=False, cwd=REPO)
    assert result.returncode == 0, result.stderr
    selection = json.loads((sweep / "selection.json").read_text(encoding="utf-8"))
    assert [(row["seed"], row["job_num"]) for row in sorted(selection["all_seeds"], key=lambda row: row["seed"])] == [
        (seed, seed - 1) for seed in range(1, 11)]
    winner = selection["winner"]
    assert (winner["seed"], winner["job_num"], winner["last_episode"]) == (7, 6, 2)
    assert winner["optimal_rule_set_path"] == str(sweep / "6" / "episode_2" / "rule_amendment" /
                                                  "optimal_rule_set.jsonl")


def test_the_inconsistency_sweep_runs_seeds_zero_to_nine_and_optimize_select_reads_every_one(capsys, monkeypatch,
                                                                                               tmp_path):
    """docs/ruleforge.md's sweep: one GPU and twelve hours a seed, both models on that GPU (tp_size 1)."""
    printed = _rendered(capsys, "ruleforge_modelspec", "--var", "task=modelspec/openai_inconsistency",
                        "--var", "run_name=inconsistency", "--gpu-count", "1", "--timeout-min", "720",
                        "--axis", "judge_model.seed=0..9", "--", "judge_model.tp_size=1", "agent_model.tp_size=1",
                        "eval_cfg.panel_max_retry_seconds=1200")
    assert [job["argv"][-1] for job in printed["jobs"]] == [f"judge_model.seed={seed}" for seed in range(10)]
    assert {(job["resources"]["gpus"], job["resources"]["timeout_min"]) for job in printed["jobs"]} == {(1, 720)}
    launch_id = printed["launch_id"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", "/models")
    monkeypatch.setenv("WANDB_GROUP_TIMESTAMP", launch_id)
    sweep = tmp_path / "experiments" / "results" / "sweep" / "modelspec" / "openai_inconsistency" / launch_id
    for member, job in enumerate(printed["jobs"]):
        _run_optimize(job["argv"][3:], monkeypatch)
        saved = yaml.safe_load((sweep / str(member) / ".hydra" / "config.yaml").read_text(encoding="utf-8"))
        assert saved["judge_model"]["seed"] == member and saved["eval_cfg"]["reasoning_prompt_style"] == "naive"
        assert saved["eval_cfg"]["judge_types"] == list(PAPER_JUDGE_TYPES[1:])
        assert saved["judge_model"]["tp_size"] == saved["agent_model"]["tp_size"] == 1
        amender = saved["rule_amendment"]
        assert (amender["intent_weight"], amender["inconsistency_weight"], amender["inconsistency_temperature"],
                amender["skip_exhausted_scenarios"]) == (0.25, 0.25, 1.0, True)
        panel = saved["eval_cfg"]
        assert (panel["panel_max_new_tokens"], panel["panel_max_retry_seconds"]) == (12288, 1200)
    capsys.readouterr()
    result = subprocess.run([sys.executable, "-m", "ruleforge", "optimize", "select", "--sweep-dir", str(sweep)],
                            capture_output=True, text=True, check=False, cwd=REPO)
    assert result.returncode == 0, result.stderr
    selection = json.loads((sweep / "selection.json").read_text(encoding="utf-8"))
    assert sorted(row["seed"] for row in selection["all_seeds"]) == list(range(10))
    assert (selection["winner"]["seed"], selection["winner"]["job_num"]) == (7, 7)


def test_the_two_model_spec_runs_the_v3_loop_on_a_judge_of_its_own_with_both_seeds_swept_together(capsys, monkeypatch,
                                                                                                  tmp_path):
    """docs/ruleforge.md's launch of an openai_inconsistency_v3 arm: the judge is Claude Haiku 5.5, the agents
    GPT-6-Luna on an engine of their own, whose seed follows the judge's."""
    printed = _rendered(capsys, "ruleforge_two_models", "--var", "task=modelspec/openai_inconsistency_v3_rlm",
                        "--var", "run_name=rlm", "--", "max_episodes=5", "+confirm_spend=true")
    assert [job["argv"][-2:] for job in printed["jobs"]] == [
        [f"judge_model.seed={seed}", f"agent_model.seed={seed}"] for seed in range(1, 6)]
    assert {(job["resources"]["gpus"], job["resources"]["kind"]) for job in printed["jobs"]} == {(0, "cpu")}
    assert all({"model@judge_model=claude-haiku-5-5", "model@agent_model=gpt-6-luna",
                "eval_cfg.reasoning_prompt_style=reasoned"} <= set(job["argv"]) for job in printed["jobs"])
    launch_id = printed["launch_id"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_GROUP_TIMESTAMP", launch_id)
    sweep = tmp_path / "experiments" / "results" / "sweep" / "modelspec" / "openai_inconsistency_v3_rlm" / launch_id
    for member, job in enumerate(printed["jobs"]):
        _run_optimize(job["argv"][3:], monkeypatch)
        saved = yaml.safe_load((sweep / str(member) / ".hydra" / "config.yaml").read_text(encoding="utf-8"))
        assert (saved["judge_model"]["model_name"], saved["agent_model"]["model_name"]) == (
            "claude-haiku-5-5", "gpt-6-luna")
        assert saved["judge_model"]["seed"] == saved["agent_model"]["seed"] == member + 1
        amender, panel = saved["rule_amendment"], saved["eval_cfg"]
        assert (amender["intent_weight"], amender["intent_gate"], amender["intent_method"], amender["intent_draws"],
                amender["inconsistency_run_cache"], amender["dedupe_candidates"], amender["rlm"]) == (
            0.0, 2.0, "rubric_changed_rules", 3, True, True, True)
        assert amender["natural_scenario_path"] == "data/populations/dev_natural_50.jsonl"
        assert (panel["reasoning_prompt_style"], panel["intent_temperature"], saved["max_episodes"]) == (
            "reasoned", 1.0, 5)
        # the run's record: the agents' engine is their own, at the judge's seed
        record = json.loads((sweep / str(member) / ".ruleforge-optimize" / "run.json").read_text(encoding="utf-8"))
        assert record["agent"]["model_name"] == "gpt-6-luna" and record["agent_settings_not_used"] == {}
        assert record["agent"]["options"]["seed"] == record["judge"]["options"]["seed"] == member + 1


def test_the_two_model_spec_takes_another_judge_agent_or_task_and_leaves_the_one_model_spec_as_it_was(capsys):
    chosen = _rendered(capsys, "ruleforge_two_models", "--var", "run_name=r", "--var", "judge=gpt-6-luna",
                       "--var", "agent=claude-haiku-5-5", "--var", "task=modelspec/openai_inconsistency_v2",
                       "--var", "prompt=naive")["jobs"][0]["argv"]
    assert chosen[3:8] == ["task=modelspec/openai_inconsistency_v2", "run_name=r", "model@judge_model=gpt-6-luna",
                           "model@agent_model=claude-haiku-5-5", "eval_cfg.reasoning_prompt_style=naive"]
    one = _rendered(capsys, "ruleforge_modelspec", "--var", "run_name=r", "--var", "model=gpt-6-luna")
    one = one["jobs"][0]["argv"]
    assert one[5:8] == ["model@judge_model=gpt-6-luna", "model@agent_model=gpt-6-luna",
                        "eval_cfg.reasoning_prompt_style=naive"] and one[-1] == "judge_model.seed=1"


@pytest.mark.parametrize("fail", ["wandb", "engine", "trainer", "train"])
def test_a_seed_that_fails_before_or_while_training_fails_its_job(capsys, monkeypatch, tmp_path, fail):
    """The program exits non-zero however a seed fails, so its SLURM job fails and ``ruleforge jobs wait`` says so."""
    printed = _rendered(capsys, "ruleforge_smoke")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", "/models")
    monkeypatch.setenv("WANDB_GROUP_TIMESTAMP", printed["launch_id"])
    with pytest.raises((SystemExit, RuntimeError)) as ended:
        _run_optimize(printed["jobs"][0]["argv"][3:], monkeypatch, fail=fail)
    if ended.type is SystemExit:
        assert ended.value.code == 1
    else:
        assert str(ended.value) == f"{fail} failed"


def test_the_smoke_runs_its_episode_through_the_program(capsys, monkeypatch, tmp_path):
    printed = _rendered(capsys, "ruleforge_smoke")
    (tmp_path / "data").symlink_to(REPO / "data")  # the configs name data/... from the job's directory
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", "/models")
    monkeypatch.setenv("WANDB_GROUP_TIMESTAMP", printed["launch_id"])
    script = RuleForgeScript()
    [run] = _run_optimize(printed["jobs"][0]["argv"][3:], monkeypatch, script=script)
    assert script.unexpected == []
    amendment = (tmp_path / "experiments" / "results" / "sweep" / "modelspec" / "openai" / printed["launch_id"] / "0"
                 / "episode_1" / "rule_amendment")
    assert (amendment / "reward_optimal.jsonl").is_file() and (amendment / "optimal_rule_set.jsonl").is_file()
    assert sorted(set(run["logged"])) == [0, 1]
