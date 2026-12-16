from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import pytest

from ruleforge.judges.batch_api import REFUSED_CODES
from ruleforge.optimize.agents.prime.relay import MASK, PATH, KeyRelay, RelayUnavailable, provider_key

KEY = "sk-the-providers-key"
FIRST = b"event: response.output_text.delta\ndata: {\"delta\": \"o\"}\n\n"
LAST = b"event: response.completed\ndata: {\"response\": {}}\n\n"


def fault(status: int, code: Optional[str] = None, **headers: str) -> Tuple[int, List[bytes], Dict[str, str]]:
    """A provider's error answer, as `Provider` takes one of its `answers`."""
    return status, [json.dumps({"error": {"message": "no", "code": code}}).encode()], headers


class Provider:
    """A stand-in for the provider's API on localhost: it records each call and answers `status` with `body`, part
    by part. With `hold` it waits for `release` after the first part; with `cut` it drops the connection there, having
    promised `promised` bytes. With `answers` (a status, a body and headers each) its calls are answered in their
    order, the last one over again."""

    def __init__(self, status: int = 200, body: Sequence[bytes] = (FIRST, LAST), *, hold: bool = False,
                 cut: bool = False, promised: Optional[int] = None,
                 answers: Optional[List[Tuple[int, List[bytes], Dict[str, str]]]] = None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.release = threading.Event()
        provider = self
        answers = answers or [(status, list(body), {})]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                sent = self.rfile.read(int(self.headers["Content-Length"]))
                provider.calls.append({"path": self.path, "headers": {name.lower(): value for name, value
                                                                      in self.headers.items()}, "body": sent})
                status, body, headers = answers[min(len(provider.calls), len(answers)) - 1]
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream" if status == 200 else "application/json")
                self.send_header("Content-Length", str(sum(map(len, body)) if promised is None else promised))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                for index, part in enumerate(body):
                    self.wfile.write(part)
                    self.wfile.flush()
                    if index == 0 and cut:
                        return
                    if index == 0 and hold:
                        assert provider.release.wait(timeout=30)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def served():
    """Start a relay before each stand-in provider a test asks for, and close them all after it. A relay's waits
    before it sends a call again are not slept: they are its `waits`."""
    opened = []

    def start(wait: Any = None, **given: Any):
        provider = Provider(**given)
        waits: List[float] = []
        relay = KeyRelay(KEY, provider.url, "gpt-x", client=httpx.Client(trust_env=False),
                         wait=wait or waits.append)
        relay.waits = waits
        opened.append((provider, relay))
        return provider, relay

    yield start
    for provider, relay in opened:
        provider.release.set()
        relay.close()
        provider.server.shutdown()
        provider.server.server_close()


def request(relay: KeyRelay, *, token: Any = None, path: str = PATH, model: str = "gpt-x") -> Dict[str, Any]:
    return {"method": "POST", "url": relay.base_url[:-len("/v1")] + path, "json": {"model": model, "input": "hi"},
            "headers": {"Authorization": f"Bearer {relay.token if token is None else token}",
                        "session_id": "s-1", "Proxy-Authorization": "kept back"}}


def ask(relay: KeyRelay, **given: Any) -> httpx.Response:
    with httpx.Client(trust_env=False) as client:
        return client.request(**request(relay, **given))


def test_a_session_s_call_goes_on_with_the_provider_s_key_in_its_token_s_place_and_its_answer_comes_back_as_it_arrives(
        served):
    provider, relay = served(hold=True)
    with httpx.Client(trust_env=False) as client, client.stream(**request(relay)) as answer:
        parts = answer.iter_bytes()
        # the first event is here while the provider still holds the rest back
        assert next(parts) == FIRST and not provider.release.is_set()
        provider.release.set()
        assert b"".join(parts) == LAST
        assert answer.status_code == 200 and answer.headers["content-type"] == "text/event-stream"
    [call] = provider.calls
    assert call["path"] == "/v1/responses" and json.loads(call["body"]) == {"model": "gpt-x", "input": "hi"}
    assert call["headers"]["authorization"] == f"Bearer {KEY}" and call["headers"]["session_id"] == "s-1"
    assert call["headers"]["accept-encoding"] == "identity" and "proxy-authorization" not in call["headers"]
    assert relay.token not in str(call["headers"])
    assert relay.base_url.startswith("http://127.0.0.1:") and KEY not in relay.token


@pytest.mark.parametrize("given, status", [
    ({"token": "another"}, 401), ({"token": KEY}, 401), ({"path": "/v1/models"}, 404),
    ({"path": "/v1/chat/completions"}, 404), ({"model": "gpt-dearer"}, 403)])
def test_a_request_without_the_token_for_another_path_or_for_another_model_is_refused_and_not_sent_on(
        served, given, status, caplog):
    provider, relay = served()
    with caplog.at_level("WARNING"):
        answer = ask(relay, **given)
    assert answer.status_code == status and answer.json()["error"]["type"] == "relay_refused"
    assert not provider.calls
    assert "refused a request" in caplog.text and KEY not in caplog.text and KEY not in answer.text


@pytest.mark.parametrize("content", [
    b"not json", b"[1]", b"", b'{"model": "gpt-dearer", "model": "gpt-x"}',
    # nested past what the reader follows
    b'{"model": "gpt-x", "input": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",
    # a call that would go on, billed, after the session and its relay are gone
    b'{"model": "gpt-x", "input": "hi", "background": true}'],
    ids=["no json", "an array", "empty", "a member twice", "nested too deep", "background"])
def test_a_body_that_is_no_json_object_names_a_member_twice_or_asks_to_run_on_is_refused(served, content):
    provider, relay = served()
    with httpx.Client(trust_env=False) as client:
        answer = client.post(relay.base_url + "/responses", content=content,
                             headers={"Authorization": f"Bearer {relay.token}"})
    assert answer.status_code == 400 and not provider.calls


def test_a_provider_s_error_is_passed_on_with_the_key_masked(served):
    quoted = json.dumps({"error": {"message": f"Incorrect API key provided: {KEY}."}}).encode()
    provider, relay = served(status=401, body=[quoted[:30], quoted[30:]])
    answer = ask(relay)
    assert answer.status_code == 401 and KEY.encode() not in answer.content and MASK in answer.content
    assert len(provider.calls) == 1


def test_a_provider_that_cannot_be_reached_or_cuts_its_error_short_is_a_502_naming_no_key(served, caplog):
    cut, relay = served(status=500, body=[b'{"error": ', b'"x"}'], cut=True, promised=100)
    with caplog.at_level("WARNING"):
        answer = ask(relay)
    assert answer.status_code == 502 and answer.json()["error"]["type"] == "relay_upstream"
    # sent again twice, after a wait that doubles, before the session is told
    assert len(cut.calls) == 3 and relay.waits == [1.0, 2.0]
    gone, relay = served()
    gone.server.shutdown()
    gone.server.server_close()
    with caplog.at_level("WARNING"):
        answer = ask(relay)
    assert answer.status_code == 502 and answer.json()["error"]["type"] == "relay_upstream"
    assert relay.waits == [1.0, 2.0]
    assert caplog.text.count("a call to the provider failed") == 6 and KEY not in caplog.text + answer.text


def test_a_call_the_provider_answers_with_a_passing_fault_is_sent_again_after_the_wait_it_names(served):
    """Prime Agent sends a failed call once: a rate limit's 429 would end a session's turn."""
    provider, relay = served(answers=[fault(429, "rate_limit_exceeded", **{"retry-after-ms": "250"}),
                                      fault(503, None, **{"Retry-After": "7"}), (200, [FIRST, LAST], {})])
    answer = ask(relay)
    assert answer.status_code == 200 and answer.content == FIRST + LAST
    assert len(provider.calls) == 3 and relay.waits == [0.25, 7.0] and relay.refusal is None
    # the same call each time, with the key
    assert len({call["body"] for call in provider.calls}) == 1
    assert all(call["headers"]["authorization"] == f"Bearer {KEY}" for call in provider.calls)


def test_a_fault_that_lasts_is_passed_on_with_when_to_ask_again_and_the_request_s_id(served, caplog):
    provider, relay = served(answers=[fault(429, "rate_limit_exceeded", **{
        "Retry-After": "3", "x-should-retry": "true", "x-request-id": "req-1", "Set-Cookie": "kept back"})])
    with caplog.at_level("WARNING"):
        answer = ask(relay)
    assert answer.status_code == 429 and answer.json()["error"]["code"] == "rate_limit_exceeded"
    assert (answer.headers["retry-after"], answer.headers["x-should-retry"], answer.headers["x-request-id"]) == (
        "3", "true", "req-1") and "set-cookie" not in answer.headers
    assert len(provider.calls) == 3 and relay.waits == [3.0, 3.0] and relay.refusal is None
    assert "answered a session's call with 429 (rate_limit_exceeded)" in caplog.text
    # a wait the provider names is not slept past the longest one, and a fault that names none doubles; any 5xx is
    # a passing fault
    long, relay = served(answers=[fault(501, None, **{"Retry-After": "86400"}), fault(522, None)])
    assert ask(relay).status_code == 522 and relay.waits == [60.0, 2.0] and len(long.calls) == 3
    # a wait named as a date is the time until it, and one that is no number or date is not waited as given
    soon = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    dated, relay = served(answers=[fault(503, None, **{"Retry-After": soon}), fault(503, None, **{
        "Retry-After": "nan", "retry-after-ms": "inf"})])
    assert ask(relay).status_code == 503 and 28 < relay.waits[0] <= 30 and relay.waits[1:] == [2.0]
    # an error of the call's own is passed on at once
    wrong, relay = served(answers=[fault(400, "invalid_request_error")])
    assert ask(relay).status_code == 400 and len(wrong.calls) == 1 and relay.waits == []


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (429, "insufficient_quota"),
                                          (404, "model_not_found")])
def test_an_error_every_further_call_would_meet_is_passed_on_once_and_the_relay_keeps_why(served, status, code):
    provider, relay = served(answers=[fault(status, code)])
    assert relay.refusal is None
    assert ask(relay).status_code == status
    assert len(provider.calls) == 1 and relay.waits == [] and relay.refusal == REFUSED_CODES[code]
    # the calls after it are not sent on: each would be refused the same way
    again = ask(relay)
    assert again.status_code == 503 and REFUSED_CODES[code] in again.json()["error"]["message"]
    assert len(provider.calls) == 1


def test_an_answer_that_begins_and_then_says_the_quota_is_spent_is_passed_on_and_the_relay_keeps_why(served):
    """A stream's status is 200 whatever follows: the refusal is an event of it."""
    said = (b'data: {"type": "response.output_text.delta", "delta": "the code insufficient_quota, '
            b'\\"type\\": \\"error\\""}\n\n')
    failed = (b'event: response.failed\ndata: {"type": "response.failed", "response": {"status": "failed", "error": '
              b'{"code": "insufficient_quota", "message": "no"}}}\n\n')
    # an answer's own text that names a code is no event of the stream's
    provider, relay = served(answers=[(200, [said, LAST], {})])
    assert ask(relay).content == said + LAST and relay.refusal is None
    # the event arrives in two parts, split inside its line
    provider, relay = served(answers=[(200, [FIRST, failed[:60], failed[60:]], {})])
    assert ask(relay).content == FIRST + failed and relay.refusal == REFUSED_CODES["insufficient_quota"]
    provider, relay = served(answers=[(200, [b'data: {"type": "error", "code": "invalid_api_key"}\r\n\r\n'], {})])
    assert ask(relay).status_code == 200 and relay.refusal == REFUSED_CODES["invalid_api_key"]
    # a failure of this call alone ends no run
    provider, relay = served(answers=[(200, [b'data: {"type": "error", "code": "server_error"}\n\n'], {})])
    assert ask(relay).status_code == 200 and relay.refusal is None


def test_a_call_is_not_sent_again_for_a_session_that_left_or_once_the_relay_closed(served):
    """Sent again, it would be billed with nobody to read its answer."""
    session = socket.socket()
    provider, relay = served(wait=lambda seconds: session.close(), answers=[fault(429, "rate_limit_exceeded")])
    body = json.dumps({"model": "gpt-x", "input": "hi"}).encode()
    session.connect(("127.0.0.1", int(relay.base_url.split(":")[2].split("/")[0])))
    session.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: relay\r\nAuthorization: Bearer " + relay.token.encode()
                    + b"\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    deadline = time.monotonic() + 10
    while not provider.calls and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.3)  # long enough for a second call, were one sent
    assert len(provider.calls) == 1
    # a relay that closes while a call waits ends the wait: the wait here is the relay's own, of a minute
    slow = Provider(answers=[fault(429, "rate_limit_exceeded", **{"Retry-After": "60"})])
    relay = KeyRelay(KEY, slow.url, "gpt-x", client=httpx.Client(trust_env=False))
    try:
        asked = threading.Thread(target=lambda: pytest.raises(httpx.HTTPError, ask, relay), daemon=True)
        asked.start()
        while not slow.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        relay.close()
        asked.join(timeout=10)
        assert not asked.is_alive() and len(slow.calls) == 1
    finally:
        slow.server.shutdown()
        slow.server.server_close()


def test_a_session_s_header_that_is_not_ascii_goes_on_as_it_came(served):
    provider, relay = served()
    given = request(relay)
    given["headers"] = {**given["headers"], "x-note": "caf\u00e9".encode("latin-1")}
    with httpx.Client(trust_env=False) as client:
        assert client.request(**given).status_code == 200
    assert provider.calls[0]["headers"]["x-note"] == "caf\u00e9"


def test_sessions_are_answered_at_once_and_one_that_leaves_before_its_answer_ends_harms_no_other(served):
    provider, relay = served(hold=True)
    with httpx.Client(trust_env=False) as client:
        with client.stream(**request(relay)) as first, client.stream(**request(relay)) as second:
            # each has its first event while the provider holds both answers' rest back
            assert next(first.iter_bytes()) == FIRST and next(second.iter_bytes()) == FIRST
            assert len(provider.calls) == 2
        # both left; the provider then ends answers no session takes
        provider.release.set()
        assert client.request(**request(relay)).content == FIRST + LAST


def test_an_answer_the_provider_cuts_short_reaches_the_session_as_one_cut_short(served):
    provider, relay = served(cut=True, promised=len(FIRST) + len(LAST))
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.RemoteProtocolError):
        with client.stream(**request(relay)) as answer:
            assert answer.status_code == 200
            assert b"".join(answer.iter_bytes()) != FIRST + LAST


def test_a_token_opens_nothing_once_its_sessions_ended_and_the_next_sessions_bear_another(served):
    """What a session left running, or a token it wrote down, asks nothing of the provider between steps."""
    provider, relay = served()
    first = relay.token
    relay.revoke()
    assert ask(relay, token=first).status_code == 401 and ask(relay, token="None").status_code == 401
    second = relay.renew()
    assert second != first and relay.token == second
    assert ask(relay, token=first).status_code == 401 and ask(relay).status_code == 200
    assert len(provider.calls) == 1


def test_a_closed_relay_answers_nothing():
    provider = Provider()
    relay = KeyRelay(KEY, provider.url, "gpt-x", client=httpx.Client(trust_env=False))
    try:
        assert ask(relay).status_code == 200
        relay.close()
        with pytest.raises(httpx.ConnectError):
            ask(relay)
    finally:
        provider.server.shutdown()
        provider.server.server_close()


def test_a_relayed_provider_s_key_is_read_from_its_variable_and_refused_unset():
    assert provider_key("openai", {"OPENAI_API_KEY": f" {KEY}\n"}) == (KEY, "https://api.openai.com/v1")
    with pytest.raises(RelayUnavailable, match="OPENAI_API_KEY is unset"):
        provider_key("openai", {"OPENAI_API_KEY": "  "})
    with pytest.raises(RelayUnavailable, match="no relay stands in for the provider 'another'"):
        provider_key("another", {"OPENAI_API_KEY": KEY})


@pytest.mark.parametrize("key", [f"{KEY}\n{KEY}", f"{KEY} {KEY}", "sk-cl\u00e9", f"{KEY}\x7f"])
def test_a_key_that_holds_a_break_a_space_or_a_character_that_is_not_ascii_is_refused_unquoted(key):
    """Sent on, such a key is a header the client refuses, in an error that quotes it."""
    with pytest.raises(RelayUnavailable, match="OPENAI_API_KEY is no key") as refused:
        provider_key("openai", {"OPENAI_API_KEY": key})
    assert KEY not in str(refused.value)
