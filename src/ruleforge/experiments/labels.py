from __future__ import annotations

from ruleforge.evaluate.estimates import CampaignEstimatesError

#: Campaign judge name (``judge_model.model_name``) to golden label; an unlisted judge is refused, not guessed.
CAMPAIGN_MODEL_LABELS = {
    "Olmo-3-32B-Think": "Olmo3-32B",
    "gemma-4-31B-it": "gemma4-31b",
    "gpt-oss-120b": "gpt-oss-120b",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-6.1-sol": "gpt-6.1-sol",
    "claude-haiku-5-5": "claude-haiku-5-5",
    "Muse-Glimmer-30B": "muse-glimmer-30b",
}


def campaign_label(model_name: str) -> str:
    """Return the golden label of a campaign judge; raise for one not listed."""
    try:
        return CAMPAIGN_MODEL_LABELS[model_name]
    except KeyError:
        raise CampaignEstimatesError(
            f"no golden label for judge {model_name!r}; add it to CAMPAIGN_MODEL_LABELS "
            "(and MODEL_DISPLAY_LABELS) rather than letting a new model land unnamed"
        ) from None
