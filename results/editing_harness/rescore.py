"""Score one or more frozen rulesets. No service access without --go."""

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from hydra import compose, initialize_config_dir
from ruleforge.optimize.held_out import (
    RuleAmendmentEnv,
    ScenarioSkips,
    _skip_unjudged,
    build_task_spec,
    reward_metrics,
    scoring_settings,
    start_judge,
)
from ruleforge.judges.batch_api import spend_confirmed


def configuration(judge="haiku"):
    model = "claude-haiku-5-5" if judge == "haiku" else "qwen4-35b-a3b"
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                "task=modelspec/openai_inconsistency_v3_rlm_clm_screened",
                "model@judge_model=" + model,
                "model@agent_model=gpt-6-luna",
                "eval_cfg.reasoning_prompt_style=reasoned",
            ],
        )
    if judge != "haiku":
        cfg.judge_model.reasoning_level = judge
        cfg.eval_cfg.save_batch_size = 500
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judge", choices=["haiku", "low", "high"])
    parser.add_argument("out", type=Path)
    parser.add_argument("rules", type=Path, nargs="+")
    parser.add_argument("--go", action="store_true", help="send paid requests")
    args = parser.parse_args()
    cfg = configuration(args.judge)
    settings = scoring_settings(cfg)
    settings = dataclasses.replace(settings, weights=dataclasses.replace(settings.weights, intent_gate=0))
    spec = build_task_spec(cfg)
    scenarios = Path("data/populations/frozen_500_r3.jsonl")
    assert scenarios.is_file() and len({p.stem for p in args.rules}) == len(args.rules)
    for p in args.rules:
        assert all(json.loads(line)["id"] and json.loads(line)["rule"] for line in p.open())
    if not args.go:
        print("Dry run", cfg.judge_model.model_name, len(args.rules), "rulesets", scenarios)
        return
    args.out.mkdir(parents=True)
    with spend_confirmed():
        backend, engine = start_judge(cfg, 16)
        env = RuleAmendmentEnv(spec, cfg.rule_amendment, backend, rewards=settings, skips=ScenarioSkips(args.out))
        env.reset(scenarios, 0)
        env.panel_seed = backend.seed
        scores, folders = {}, {}
        for i, p in enumerate(args.rules):
            d = folders[i] = args.out / p.stem
            d.mkdir()
            path = d / "posterior_sample.jsonl"
            shutil.copyfile(p, path)
            scores[i] = env.get_reward(path, d, candidate=i)
        _skip_unjudged(env, list(scores))
        for i, r in env.compared(scores, folders).items():
            print(args.rules[i].stem, reward_metrics(r))


if __name__ == "__main__":
    main()
