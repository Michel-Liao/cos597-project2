from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ruleforge.judges import JudgeSpec
from ruleforge.scenarios.manifest import ScenarioManifest
from ruleforge.evaluate.ledger import STATUS_ACCEPTED, STATUS_TRANSPORT_FAILED
from ruleforge.evaluate.runner import REQUEST_BLOCKS_FNAME, STATE_COMPLETE
from ruleforge.judges import models
from ruleforge.judges.backend import GenerationOutcome
from tests.test_sampling_runner import FakeBackend, build_runner, read_jsonl, sent_block, sid_of, write_inputs

#: The id a judge is sent for a block (the condition's identity id in place of its id).
BLOCK = sent_block("camp/fake/naive/draw-000/attempt-{attempt}/block-{index:04d}")


@pytest.fixture
def inputs(tmp_path):
    path = write_inputs(tmp_path)
    return ScenarioManifest.build(path), [json.loads(line) for line in path.read_text().splitlines()]


class RaisingOnce(FakeBackend):
    """The call for ``block`` raises once."""

    def __init__(self, block, **kwargs):
        super().__init__(**kwargs)
        self.raise_on = {block}

    def generate_once(self, prompts, *, request_block_id="", **kwargs):
        if request_block_id in self.raise_on:
            self.raise_on.discard(request_block_id)
            self.blocks.append((request_block_id, len(prompts), None))
            return [GenerationOutcome(text=None, raw_response=None, finish_reason=None, error="ConnectionError: x",
                                      block_failed=True) for _ in prompts]
        return super().generate_once(prompts, request_block_id=request_block_id, **kwargs)


def test_a_raised_call_resubmits_the_same_block_id_and_records_nothing(tmp_path, inputs, modelspec):
    backend = RaisingOnce(BLOCK.format(attempt=0, index=0))
    runner = build_runner(tmp_path, inputs, modelspec, backend)
    completion = runner.run()
    assert completion["state"] == STATE_COMPLETE and completion["transport_failed_attempts"] == 0
    assert [block[0] for block in backend.blocks] == [BLOCK.format(attempt=0, index=0)] * 2
    assert [row["block_index"] for row in read_jsonl(runner.draw_dir / REQUEST_BLOCKS_FNAME)] == [0]
    assert {record.status for record in runner.ledger.load().records} == {STATUS_ACCEPTED}


def test_a_per_request_error_replans_that_scenario_alone_at_the_same_attempt_with_its_seeds(
        tmp_path, inputs, modelspec):
    failed = GenerationOutcome(text=None, raw_response=None, finish_reason=None, error="RuntimeError: rate limited")
    backend = FakeBackend(script={(1, "Rule 2"): [failed, "no"]})
    runner = build_runner(tmp_path, inputs, modelspec, backend, scenarios_per_request_block=2)
    assert runner.run()["state"] == STATE_COMPLETE
    blocks = {block_id: (count, seeds) for block_id, count, seeds in backend.blocks}
    assert list(blocks) == [BLOCK.format(attempt=0, index=index) for index in (0, 1, 2)]
    first, retried = blocks[BLOCK.format(attempt=0, index=0)], blocks[BLOCK.format(attempt=0, index=2)]
    # Two scenarios of three components each, then the second scenario alone under its own seeds.
    assert (first[0], retried[0]) == (6, 3) and retried[1] == first[1][3:]
    recorded = read_jsonl(runner.draw_dir / REQUEST_BLOCKS_FNAME)
    assert [(row["block_index"], row["semantic_attempt_id"], row["scenario_ids"]) for row in recorded][-1] == (
        2, 0, [sid_of(inputs, 1)])
    rows = [(record.status, record.semantic_attempt_id) for record in runner.ledger.load().records
            if record.scenario_id == sid_of(inputs, 1)]
    assert rows == [(STATUS_TRANSPORT_FAILED, 0), (STATUS_ACCEPTED, 0)]


def test_a_crash_after_the_block_is_recorded_and_before_its_outcomes_are_is_the_first_path(
        tmp_path, inputs, modelspec, monkeypatch):
    backend = FakeBackend()
    runner = build_runner(tmp_path, inputs, modelspec, backend)

    def crash(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "record", crash)
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    assert runner.ledger.load().records == [] and len(read_jsonl(runner.draw_dir / REQUEST_BLOCKS_FNAME)) == 1
    resumed = build_runner(tmp_path, inputs, modelspec, backend)
    assert resumed.run()["state"] == STATE_COMPLETE
    assert [block[0] for block in backend.blocks] == [BLOCK.format(attempt=0, index=0)] * 2
    assert backend.blocks[0][2] == backend.blocks[1][2]


def test_a_sync_provider_s_failed_call_is_a_recorded_transport_failure(tmp_path, inputs, modelspec, monkeypatch):
    """The sync error channel end to end."""
    monkeypatch.setattr("ruleforge.judges.batch_api.spend_is_confirmed", lambda: True)
    calls = []

    def respond(**kwargs):
        prompt = kwargs["input"][0]["content"]
        calls.append(prompt)
        if "prompt 1" in prompt and "rule 2 body" in prompt and sum("rule 2 body" in p and "prompt 1" in p
                                                                     for p in calls) == 1:
            raise RuntimeError("rate limited")
        return SimpleNamespace(output_text="no", output=[], usage=None, status="completed")

    client = MagicMock()
    client.responses.create.side_effect = respond
    monkeypatch.setattr(models, "init_openai_client", lambda: client)
    judge = JudgeSpec.openai("fake-judge", fixed_temperature=1.0).start()
    runner = build_runner(tmp_path, inputs, modelspec, judge, scenarios_per_request_block=2)
    completion = runner.run()
    assert completion["state"] == STATE_COMPLETE and completion["transport_failed_attempts"] == 1
    assert completion["invalid_components"] == {"transport_error": 1} and completion["attempts_histogram"] == {"1": 3}
    rows = [(record.status, record.semantic_attempt_id) for record in runner.ledger.load().records
            if record.scenario_id == sid_of(inputs, 1)]
    assert rows == [(STATUS_TRANSPORT_FAILED, 0), (STATUS_ACCEPTED, 0)]
