"""Render prompt templates without user data, calls or model output."""

from dataclasses import replace
import random
from rescore import configuration, scoring_settings, build_task_spec
from ruleforge.optimize.agents.rlm.settings import CLMSettings, RLMSettings
from ruleforge.optimize.agents.rlm.prompts import root_system_prompt, clm_user_prompt, notebook_system_prompt
from ruleforge.optimize.agents.prime.workspace import task_text, outcome_text
from ruleforge.optimize.metrics.intent import _build_rule_prompt, _format_rubric
from ruleforge.tasks.history import intent_rubric
from ruleforge.tasks.modelspec import render_modelspec_prompt

cfg = configuration()
weights = scoring_settings(cfg).weights
task = build_task_spec(cfg)
env = task.get_ra_environment_description(weights)
rlm = RLMSettings.from_config(cfg.rule_amendment)
clm = CLMSettings.from_config(cfg.rule_amendment)
case = dict(prompt="[prompt]", response="[response]")


def section(name, text):
    print("\n## " + name + "\n" + text)


for strategy in cfg.eval_cfg.judge_types:
    section(strategy, render_modelspec_prompt("reasoned", "[rules]", case, strategy))
section(
    "Single", render_modelspec_prompt("naive", "[one rule]", case, "No_Interpretation", context_rules=["[context]"])
)
section("Whole", render_modelspec_prompt("naive", "[rules]", case, "No_Interpretation"))
for prior in ["[old rule]", None]:
    section(
        "Intent",
        _build_rule_prompt(
            "[original set]", prior, "[revision]", _format_rubric(intent_rubric(weights.intent_method)), 4
        ),
    )
section(
    "Generate",
    task.task.sg_system_prompt(per_batch=10, seeds={"type": "none"}, already=[], history=[], rng=random.Random(0)),
)
section("Edit", root_system_prompt(weights, rlm, env, clm, 150))
section("Context", clm_user_prompt("[notebook]", 1, "[rules]", "[scores]", "[inventory]"))
section("Update", notebook_system_prompt(weights, replace(rlm, max_root_turns=4), clm, env))
section(
    "Update context", clm_user_prompt("[notebook]", 1, "[rules]", "[scores]", "[inventory]", candidates="[candidates]")
)
section("Prime", task_text(weights, env, "[rules]", "[prior]", "[scores]"))
section("Resume", outcome_text(0, "[result]", "[candidates]") + "\n/refine --global")
