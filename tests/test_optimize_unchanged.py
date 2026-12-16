from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_optimize_inconsistency import weighted_run
from tests.test_optimize_skips import Exhausting, Regenerating

REPO = Path(__file__).resolve().parents[1]
#: What a scripted run writes and sends its judge and its agents under each of ``CASES``, as sha256 digests. Made by
#: running ``unchanged_digests`` in a tree extracted from fc6433a4 (``git archive fc6433a4``, with this file copied
#: into its tests/ and its src/ first on the path) and writing its result with ``json.dumps(..., indent=1,
#: sort_keys=True)``. It holds what that commit did before the inconsistency term's feedback, the incumbent's scoring
#: and the deduplicated accumulated set, which every case leaves off. Regenerate it only from fc6433a4's tree:
#: regenerating it at HEAD would make the test compare HEAD with itself.
UNCHANGED = Path(__file__).resolve().parent / "fixtures" / "optimize" / "without_feedback_incumbent_dedupe.json"
#: Each case's run: a scripted two-episode run (``weighted_run``) with these settings.
CASES: dict[str, dict[str, Any]] = {
    "no term": {"inconsistency_weight": 0.0},
    "no term, intent weight 1, skipping": {"inconsistency_weight": 0.0, "intent_weight": 1.0,
                                           "skip_exhausted_scenarios": True},
    "the term with openai_inconsistency's skipping": {"skip_exhausted_scenarios": True},
    "the term, skipping what runs out, a scenario generated twice": {
        "skip_exhausted_scenarios": True, "panel": {"panel_num_tries": 2}},
}
#: The last case's judge runs out on two scenarios and its scenario generator writes one of them again.
SCRIPTED = {"the term, skipping what runs out, a scenario generated twice": (Exhausting, Regenerating)}
#: Written with the time a judgment took, which a slow machine rounds differently.
TIMED = "evaluation_time.jsonl"
#: A run's record of how it ended (core.constants.RUN_END_FNAME, named here as fc6433a4's tree has no such constant).
RUN_END_FNAME = "run_end.json"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def written(out: Path, requests: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """The digest of each file a run wrote under ``out`` and of each requester's requests, the run's directory and the
    checkout named (``<out>``, ``<repo>``). A run's record of how it ended is later than the runs recorded here, and
    tests/test_optimize.py reads it."""

    def named(text: str) -> str:
        return text.replace(str(out), "<out>").replace(str(REPO), "<repo>")

    digests = {path.relative_to(out).as_posix(): _digest(named(path.read_text(encoding="utf-8")))
               for path in sorted(out.rglob("*")) if path.is_file() and path.name not in (TIMED, RUN_END_FNAME)}
    digests.update({f"requests to the {name}": _digest(named(json.dumps(sent, sort_keys=True)))
                    for name, sent in requests.items()})
    return digests


def run_case(out: Path, case: str) -> dict[str, str]:
    """Run ``case`` into ``out`` and return its digests (``written``)."""
    scripts = dict(zip(("script", "agent_script"), (script() for script in SCRIPTED.get(case, ()))))
    _, judge, agent = weighted_run(out, **scripts, **CASES[case])
    return written(out, {"judge": judge.requests, "agents": agent.requests})


def unchanged_digests(tmp_path: Path) -> dict[str, dict[str, str]]:
    """Each case's digests."""
    return {case: run_case(tmp_path / str(number), case) for number, case in enumerate(CASES)}


@pytest.mark.parametrize("case", list(CASES))
def test_a_run_with_the_new_settings_off_writes_and_asks_what_it_did_before_them(tmp_path, case):
    """Byte for byte, every file and every prompt: the new settings off, a run is the one it was before them."""
    expected = json.loads(UNCHANGED.read_text(encoding="utf-8"))[case]
    assert run_case(tmp_path / "run", case) == expected
