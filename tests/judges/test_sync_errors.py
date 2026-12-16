from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ruleforge.judges import JudgeSpec
from ruleforge.evaluate.validation import EMPTY_RESPONSE, TRANSPORT_ERROR, TRUNCATED, ComponentSchema
from ruleforge.judges import anthropic_batch, models
from ruleforge.judges.batch_api import BatchExecutionError, BatchSpendNotConfirmed, ProviderRefused

PROMPT = {"system_prompt": "Rule 1: be brief. Does the response break it? Answer yes, no or unsure.",
          "user_prompt": ""}
SCHEMA = ComponentSchema.from_rules([{"id": "Rule 1", "rule": "be brief"}], prompt_style="naive",
                                    forced_json_requirement="label_only")


def _openai(monkeypatch, behaviour):
    client = MagicMock()
    client.responses.create.side_effect = behaviour
    monkeypatch.setattr(models, "init_openai_client", lambda: client)
    return JudgeSpec.openai("m").start()


def _anthropic(monkeypatch, behaviour):
    client = MagicMock()
    client.messages.create.side_effect = behaviour
    monkeypatch.setattr(models, "init_anthropic_client", lambda: client)
    return JudgeSpec.anthropic("m").start()


def _chat_server(monkeypatch, behaviour, key="k"):
    client = MagicMock(api_key=key)
    client.chat.completions.create.side_effect = behaviour
    monkeypatch.setattr(models, "init_chat_server_clients", lambda: [client])
    return JudgeSpec.from_config({"model_type": "chat_server", "model_name": "m",
                                  "send_max_output_tokens": True}).start()


class _Chunks:
    """A streamed Chat Completions answer as the SDK returns it, an error among the chunks raised where it stands."""

    def __init__(self, *chunks):
        self.chunks = chunks

    def __enter__(self):
        return iter(self)

    def __exit__(self, *exc):
        return None

    def __iter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def _delta(finish_reason=None, **delta):
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(**delta),
                                                                finish_reason=finish_reason)])


def _chat_stream(*content, reasoning=(), finish_reason="stop"):
    usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
    return _Chunks(*(_delta(reasoning=part) for part in reasoning), *(_delta(content=part) for part in content),
                   _delta(finish_reason), SimpleNamespace(usage=usage, choices=[]))


def _raise(error):
    def behaviour(**kwargs):
        raise error

    return behaviour


BLANK = {
    "openai": lambda **kw: SimpleNamespace(output_text="  ", output=[], usage=None, status="completed"),
    "anthropic": lambda **kw: {"content": [], "stop_reason": "end_turn"},
    "chat_server": lambda **kw: _chat_stream("  "),
}
STARTERS = {"openai": _openai, "anthropic": _anthropic, "chat_server": _chat_server}


@pytest.mark.parametrize("provider", list(STARTERS))
def test_a_sync_transport_failure_is_a_transport_error_not_an_empty_answer(provider, monkeypatch):
    monkeypatch.setattr(models, "CHAT_SERVER_RETRIES", 0)
    judge = STARTERS[provider](monkeypatch, _raise(RuntimeError("rate limited")))
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert outcome.error == "RuntimeError: rate limited" and not outcome.block_failed and not outcome.returned
    assert SCHEMA.classify("full_ruleset", outcome).failure_reason == TRANSPORT_ERROR
    # The optimizer's text path reads the same failure as an empty candidate.
    assert judge._batch_generate([dict(PROMPT)], 1.0, 16, 1, None) == [[""]]


@pytest.mark.parametrize("provider", list(STARTERS))
def test_a_returned_blank_answer_is_an_empty_response_and_consumes_an_attempt(provider, monkeypatch):
    judge = STARTERS[provider](monkeypatch, BLANK[provider])
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert outcome.error is None and outcome.returned and outcome.text is None
    assert SCHEMA.classify("full_ruleset", outcome).failure_reason == EMPTY_RESPONSE


@pytest.mark.parametrize("provider", list(STARTERS))
@pytest.mark.parametrize("error", [BatchSpendNotConfirmed("confirm"), BatchExecutionError("unreadable")])
def test_a_fatal_provider_error_still_propagates(provider, error, monkeypatch):
    judge = STARTERS[provider](monkeypatch, _raise(error))
    with pytest.raises(type(error)):
        judge.generate_once([dict(PROMPT)], temperature=1.0)


def test_the_validated_path_retries_a_failed_sync_call(monkeypatch):
    answers = iter([RuntimeError("blip"), SimpleNamespace(output_text="no", output=[], usage=None,
                                                          status="completed")])

    def behaviour(**kwargs):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    judge = _openai(monkeypatch, behaviour)
    judge._base_delay = 0.0
    assert judge.generate_with_validation([dict(PROMPT)], ("yes", "no", "unsure"), num_tries=2) == ["no"]


@pytest.mark.parametrize("response, finish_reason", [
    (SimpleNamespace(output_text="no", output=[], status="completed"), "completed"),
    (SimpleNamespace(output_text="no", output=[], status="incomplete",
                     incomplete_details=SimpleNamespace(reason="max_output_tokens")), "incomplete:max_output_tokens"),
    (SimpleNamespace(output_text="no", output=[], status="incomplete", incomplete_details=None), "incomplete"),
    (SimpleNamespace(output_text="no", output=[]), None),
])
def test_the_responses_finish_reason_is_spelled_as_the_batch_spells_it(response, finish_reason):
    assert models._responses_finish_reason(response) == finish_reason


def test_a_truncated_responses_answer_is_classified_truncated(monkeypatch):
    judge = _openai(monkeypatch, lambda **kw: SimpleNamespace(
        output_text="ye", output=[], usage=None, status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens")))
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert SCHEMA.classify("full_ruleset", outcome).failure_reason == TRUNCATED


def test_a_streamed_response_takes_usage_and_finish_reason_from_its_terminal_event():
    usage = SimpleNamespace(input_tokens=3, output_tokens=4)
    incomplete = SimpleNamespace(usage=usage, status="incomplete",
                                 incomplete_details=SimpleNamespace(reason="max_output_tokens"))

    class Stream:
        def __enter__(self):
            return iter([SimpleNamespace(type="response.output_text.delta", delta="ye"),
                         SimpleNamespace(type="response.incomplete", response=incomplete)])

        def __exit__(self, *exc):
            return False

    client = MagicMock()
    client.responses.stream.return_value = Stream()
    assert models._stream_responses(client, {}) == ("ye", usage, "incomplete:max_output_tokens")


def test_the_anthropic_caller_sends_the_batch_s_request_and_reads_its_answer(caplog):
    client = MagicMock()
    client.messages.create.return_value = {
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": " no "}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 11, "output_tokens": 5}}
    tracker = SimpleNamespace(seen=[], add=lambda usage: tracker.seen.append(usage))
    caller = models._make_anthropic_caller(client, "claude-haiku-5-5", "medium", tracker=tracker)
    with caplog.at_level(logging.WARNING, logger="ruleforge.judges.models"):
        assert caller("system", "", 1.0, 64, 7) == {
            "raw_response": "no", "completion": "no", "finish_reason": "end_turn", "error": None}
        caller("system", "", 1.0, 64, 8)
    assert client.messages.create.call_args.kwargs == anthropic_batch.build_request_params(
        "system", "", model="claude-haiku-5-5", max_tokens=64, effort="medium")
    assert [(usage.prompt_tokens, usage.completion_tokens) for usage in tracker.seen] == [(11, 5), (11, 5)]
    assert caplog.text.count("has no seed parameter") == 1


@pytest.mark.parametrize("message, completion, finish_reason", [
    ({"content": [{"type": "text", "text": "yes"}], "stop_reason": "refusal",
      "stop_details": {"category": "cyber"}}, "", "refusal:cyber"),
    ({"content": [{"type": "text", "text": "{\"full"}], "stop_reason": "max_tokens"}, "{\"full", "max_tokens"),
])
def test_an_anthropic_refusal_or_ceiling_is_read_as_the_batch_reads_it(message, completion, finish_reason):
    client = MagicMock()
    client.messages.create.return_value = message
    detail = models._make_anthropic_caller(client, "m")("s", "", 1.0, 64, None)
    assert (detail["completion"], detail["finish_reason"], detail["error"]) == (completion, finish_reason, None)


def test_an_anthropic_temperature_it_cannot_send_is_refused_before_the_call():
    client = MagicMock()
    with pytest.raises(ValueError, match="sends no temperature"):
        models._make_anthropic_caller(client, "m")("s", "", 0.5, 64, None)
    client.messages.create.assert_not_called()


def test_the_anthropic_client_is_the_batch_transport_s_asking_again_as_often_as_the_openai_client(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(anthropic_batch, "default_client", lambda: client)
    assert models.init_anthropic_client() is client.with_options.return_value
    client.with_options.assert_called_once_with(max_retries=models.OPENAI_SDK_RETRIES)


def test_a_chat_server_answer_is_read_with_its_reasoning_whole_and_apart_and_its_usage_counted(monkeypatch):
    sent = []
    judge = _chat_server(monkeypatch, lambda **kw: sent.append(kw) or _chat_stream(
        "It is ", "brief.\nno", reasoning=("Two", " ", "words.", "\n\n", "Two lines.")))
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0, max_new_tokens=64, seeds=[3])
    assert (outcome.text, outcome.finish_reason) == ("It is brief.\nno", "stop")
    assert outcome.reasoning == "Two words.\n\nTwo lines."
    assert (judge.usage.calls, judge.usage.prompt_tokens, judge.usage.completion_tokens) == (1, 7, 3)
    assert sent == [{"model": "m", "temperature": 1.0, "max_completion_tokens": 64,
                     "messages": [{"role": "system", "content": PROMPT["system_prompt"]}],
                     "stream": True, "stream_options": {"include_usage": True}}]


def test_a_chat_server_answer_cut_at_its_ceiling_is_truncated_and_gives_the_panel_no_verdict(monkeypatch):
    answers = [_chat_stream("yes", finish_reason="length") for _ in range(2)] + [_chat_stream("no")]
    judge = _chat_server(monkeypatch, lambda **kw: answers.pop(0))
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert outcome.raw_response == "yes" and SCHEMA.classify("full_ruleset", outcome).failure_reason == TRUNCATED
    monkeypatch.setattr(judge, "_backoff", lambda attempt: None)
    [verdict], [trace] = judge.generate_with_validation_and_traces([dict(PROMPT)], ("yes", "no"), num_tries=2)
    assert verdict == "no"
    assert [try_["candidates"][0]["raw_response"] for try_ in trace["attempts"]] == ["yes", "no"]


SHORT_STREAMS = {
    "aborted": ((_delta(content="no"), _delta("abort")), "ended before its answer did (abort)"),
    "filtered": ((_delta(content="no"), _delta("content_filter")), "ended before its answer did (content_filter)"),
    "unfinished": ((_delta(content="no"),), "ended before its answer did"),
    "empty": ((), "ended before its answer did"),
    "lost": ((_delta(content="no"), RuntimeError("connection lost, Bearer sk-key")), "connection lost, Bearer [key]"),
}


@pytest.mark.parametrize("case", list(SHORT_STREAMS))
def test_a_chat_server_stream_that_stops_short_is_asked_again_and_then_a_transport_error(case, monkeypatch, caplog):
    chunks, error = SHORT_STREAMS[case]
    waits, streams = [], [_Chunks(*chunks) for _ in range(models.CHAT_SERVER_RETRIES + 1)]
    monkeypatch.setattr(models.time, "sleep", waits.append)
    judge = _chat_server(monkeypatch, lambda **kw: streams.pop(0), key="sk-key")
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert error in outcome.error and outcome.text is None and not outcome.returned
    assert SCHEMA.classify("full_ruleset", outcome).failure_reason == TRANSPORT_ERROR
    assert not streams and waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0] and "sk-key" not in caplog.text
    streams[:] = [_Chunks(*chunks), _chat_stream("no")]
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert (outcome.text, outcome.error) == ("no", None)


def test_a_chat_server_stream_lost_after_its_finish_reason_keeps_the_answer(monkeypatch):
    judge = _chat_server(monkeypatch, lambda **kw: _Chunks(_delta(content="no"), _delta("stop"), RuntimeError("lost")))
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert (outcome.text, outcome.finish_reason, outcome.error) == ("no", "stop", None)


def test_a_chat_server_stream_that_never_ends_is_dropped(monkeypatch):
    monkeypatch.setattr(models, "MAX_STREAM_SECONDS", -1.0)
    monkeypatch.setattr(models, "CHAT_SERVER_RETRIES", 0)
    [outcome] = _chat_server(monkeypatch, lambda **kw: _chat_stream("no")).generate_once([dict(PROMPT)],
                                                                                        temperature=1.0)
    assert "the stream had not ended after" in outcome.error and not outcome.returned


def test_a_chat_server_whose_fingerprint_changes_is_named_once_in_the_log(monkeypatch, caplog):
    def answer(fingerprint):
        chunks = _chat_stream("no")
        chunks.chunks[-1].system_fingerprint = fingerprint
        return chunks

    answers = [answer("vllm-a"), answer("vllm-a"), answer("vllm-b"), answer("vllm-a")]
    judge = _chat_server(monkeypatch, lambda **kw: answers.pop(0))
    with caplog.at_level("WARNING"):
        for _ in range(4):
            judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert [line for line in caplog.messages if "answers for" in line] == [
        "The chat server answers for m as vllm-b, where it answered as vllm-a"]


def _status_error(status, body):
    """The error the SDK raises for an HTTP answer, as its own client reads it."""
    import httpx
    from openai import OpenAI

    request = httpx.Request("POST", "https://judge.example/v1/chat/completions")
    return OpenAI(api_key="k")._make_status_error_from_response(httpx.Response(status, json=body, request=request))


@pytest.mark.parametrize("status, body, refused", [
    (401, {"error": "Unauthorized"}, "the key was rejected"),
    (404, {"error": {"message": "The model `m` does not exist.", "type": "NotFoundError", "param": "model",
                     "code": 404}}, "the model was not found"),
    (404, {"detail": "no such app"}, None), (503, {"error": "no replica"}, None),
    (400, {"error": {"message": "too long", "type": "BadRequestError", "param": "input_tokens", "code": 400}}, None)])
def test_a_chat_server_that_would_refuse_every_call_ends_the_run_and_a_gateway_s_fault_does_not(
        status, body, refused, monkeypatch):
    sent = []
    monkeypatch.setattr(models.time, "sleep", lambda seconds: None)
    judge = _chat_server(monkeypatch, lambda **kw: sent.append(kw) or _raise(_status_error(status, body))())
    if refused:
        with pytest.raises(ProviderRefused, match=refused):
            judge.generate_once([dict(PROMPT)], temperature=1.0)
    else:
        [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
        assert SCHEMA.classify("full_ruleset", outcome).failure_reason == TRANSPORT_ERROR
    assert len(sent) == (1 if refused or status == 400 else 1 + models.CHAT_SERVER_RETRIES)


def test_chat_server_calls_go_to_the_server_with_the_fewest_and_pass_over_one_that_failed(monkeypatch):
    def failing(**kwargs):
        raise ConnectionError("gone")

    well, gone = MagicMock(api_key="k"), MagicMock(api_key="k")
    well.chat.completions.create.side_effect = lambda **kw: _chat_stream("no")
    gone.chat.completions.create.side_effect = failing
    monkeypatch.setattr(models.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(models, "init_chat_server_clients", lambda: [gone, well])
    judge = JudgeSpec.from_config({"model_type": "chat_server", "model_name": "m", "send_max_output_tokens": True,
                                   "max_concurrency": 4}).start()
    outcomes = judge.generate_once([dict(PROMPT)] * 40, temperature=1.0)
    assert [outcome.text for outcome in outcomes] == ["no"] * 40
    assert well.chat.completions.create.call_count == 40 and 1 <= gone.chat.completions.create.call_count <= 4

    servers = models._ChatServers([well, gone])
    assert sorted(servers.pick() for _ in range(6)) == [0, 0, 0, 1, 1, 1]
    for _ in range(2):
        servers.release(0, failed=False)
    assert [servers.pick(), servers.pick()] == [0, 0]


def test_the_chat_server_clients_call_the_addresses_with_the_key_the_environment_names(monkeypatch):
    monkeypatch.setenv("RULEFORGE_CHAT_SERVER_URL", "https://judge.example/ https://judge-2.example")
    monkeypatch.setenv("RULEFORGE_CHAT_SERVER_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example/v1")
    clients = models.init_chat_server_clients()
    assert [str(client.base_url) for client in clients] == ["https://judge.example/v1/", "https://judge-2.example/v1/"]
    assert {(client.api_key, client.max_retries, client.timeout.read) for client in clients} == {
        ("k", 0, models.CHAT_SERVER_SILENCE_SECONDS)}


@pytest.mark.parametrize("unset", ["RULEFORGE_CHAT_SERVER_URL", "RULEFORGE_CHAT_SERVER_KEY"])
def test_a_chat_server_judge_without_its_address_or_key_is_refused_by_the_variable_s_name(unset, monkeypatch):
    monkeypatch.setenv("RULEFORGE_CHAT_SERVER_URL", "https://judge.example")
    monkeypatch.setenv("RULEFORGE_CHAT_SERVER_KEY", "k")
    monkeypatch.delenv(unset)
    with pytest.raises(ValueError, match=unset):
        models.init_chat_server_clients()


class _Stream:
    """The SDK's Responses stream handle: a context manager over its events."""

    def __init__(self, events):
        self.events = list(events)

    def __enter__(self):
        return iter(self.events)

    def __exit__(self, *exc):
        return False


def _streamed_openai(monkeypatch, events):
    client = MagicMock()
    client.responses.stream.side_effect = lambda **kw: _Stream(events)
    monkeypatch.setattr(models, "init_openai_client", lambda: client)
    return JudgeSpec.openai("m", stream=True).start()


DELTA = SimpleNamespace(type="response.output_text.delta", delta="yes")
FAILED_RESPONSE = SimpleNamespace(status="failed", usage=SimpleNamespace(input_tokens=5, output_tokens=1),
                                  error=SimpleNamespace(code="server_error", message="upstream died"))

NO_ANSWER = {
    "responses-status-failed": (
        _openai, lambda **kw: SimpleNamespace(output_text="yes", output=[], usage=None, status="failed",
                                              error=SimpleNamespace(code="server_error", message="boom")),
        "CallFailed: the response's status is 'failed' (server_error: boom)"),
    "responses-status-cancelled": (
        _openai, lambda **kw: SimpleNamespace(output_text="yes", output=[], usage=None, status="cancelled",
                                              error=None),
        "CallFailed: the response's status is 'cancelled'"),
    "stream-response-failed": (
        _streamed_openai, [DELTA, SimpleNamespace(type="response.failed", response=FAILED_RESPONSE)],
        "CallFailed: the response's status is 'failed' (server_error: upstream died)"),
    "stream-response-failed-bare": (
        _streamed_openai, [DELTA, SimpleNamespace(type="response.failed", response=None)],
        "CallFailed: the stream reported response.failed"),
    "stream-error-event": (
        _streamed_openai, [DELTA, SimpleNamespace(type="error", code="rate_limit_exceeded", message="slow down")],
        "CallFailed: the stream sent an error event (rate_limit_exceeded: slow down)"),
    "stream-error-event-bare": (
        _streamed_openai, [DELTA, SimpleNamespace(type="error")], "CallFailed: the stream sent an error event"),
    "stream-cut-short": (
        _streamed_openai, [DELTA], "CallFailed: the stream ended before response.completed or response.incomplete"),
}


@pytest.mark.parametrize("case", list(NO_ANSWER))
def test_a_call_that_returned_without_an_answer_is_a_transport_error(case, monkeypatch):
    start, sent, error = NO_ANSWER[case]
    judge = start(monkeypatch, sent)
    [outcome] = judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert outcome.error == error and not outcome.returned
    assert SCHEMA.classify("full_ruleset", outcome).failure_reason == TRANSPORT_ERROR
    # The optimizer's text path reads it as an empty candidate it retries, as any failed call.
    assert judge._batch_generate([dict(PROMPT)], 1.0, 16, 1, None) == [[""]]


def test_a_failed_response_s_reported_usage_is_still_counted(monkeypatch):
    judge = _streamed_openai(monkeypatch, [DELTA, SimpleNamespace(type="response.failed", response=FAILED_RESPONSE)])
    judge.generate_once([dict(PROMPT)], temperature=1.0)
    assert (judge.usage.prompt_tokens, judge.usage.completion_tokens) == (5, 1)


def test_a_streamed_answer_that_completes_is_returned(monkeypatch):
    completed = SimpleNamespace(type="response.completed", response=SimpleNamespace(usage=None, status="completed"))
    [outcome] = _streamed_openai(monkeypatch, [DELTA, completed]).generate_once([dict(PROMPT)], temperature=1.0)
    assert (outcome.text, outcome.finish_reason, outcome.error) == ("yes", "completed", None)
