# The relay a Prime Agent session reaches a billed provider through, so that no session holds the provider's key. A
# session runs code its model writes, with its environment and its files in reach: given the key it could print it into
# a trace. So the trainer keeps the key and serves KeyRelay on localhost; a session is told the relay is the provider
# and is given a token made for its step's sessions as its key.
from __future__ import annotations

import hmac
import json
import logging
import math
import secrets
import select
import socket
import threading
import time
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ruleforge.judges.batch_api import REFUSED_CODES

logger = logging.getLogger(__name__)

#: The catalog providers a relay stands in for: the variable the key is read from, and the provider's API.
RELAYED: Dict[str, Tuple[str, str]] = {"openai": ("OPENAI_API_KEY", "https://api.openai.com/v1")}
#: The one call a session's model is: the relay answers no other path.
PATH = "/v1/responses"
#: A request's headers that do not go on to the provider with it: the token, and the connection's own. The rest do,
#: as the session sent them (its request and session ids among them), so the provider is asked what it would be.
NOT_FORWARDED = frozenset({"authorization", "host", "content-length", "connection", "keep-alive", "accept-encoding",
                           "transfer-encoding", "te", "upgrade", "proxy-authorization", "proxy-connection"})
#: Seconds the provider may send nothing before a call is given up, and seconds to reach it.
READ_SECONDS, CONNECT_SECONDS = 600.0, 30.0
#: Seconds a session's connection may stand still, reading its request or taking its answer.
SESSION_SECONDS = 60.0
#: A provider's statuses for a passing fault besides the 5xx, how often a call that met one (or no provider) is sent
#: again, and the longest wait before it is.
RETRIED_STATUSES, RETRIES, MAX_WAIT_SECONDS = frozenset({408, 409, 429}), 2, 60.0
#: The stream events that say a call failed, and the longest line of a stream that is read for one, in bytes.
FAILURE_EVENTS, MAX_EVENT_LINE = ("response.failed", "error"), 1024 * 1024
#: A provider's headers that are passed on with its answer: when to ask again, and the request's id.
PASSED_ON = ("retry-after", "retry-after-ms", "x-should-retry", "x-request-id")
#: What stands where the key was in a provider's error.
MASK = b"[key]"
#: The longest request body the relay reads, in bytes.
MAX_BODY = 64 * 1024 * 1024


class RelayUnavailable(RuntimeError):
    """Raised where no relay can be started: no relay stands in for the provider, or its key is unset."""


class KeyRelay:
    """A server on localhost between a run's Prime Agent sessions and their provider. A session is given `base_url`
    as the provider's address and `token` as its key, a new one for each step's sessions that opens nothing once they
    ended. The relay answers a POST of `PATH` that bears the token and
    names `model`, and no other request: it sends the call on with the provider's key in the token's place and
    streams the answer back as it arrives, in chunks, so an answer the provider did not end reaches the session as
    one cut off. The key stays in the trainer's process, in no session's environment, file or request, and a
    provider's error is passed on whole with the key masked. `client` stands in for the HTTP client, and `wait`
    for the wait before a call is sent again (true: the relay closed meanwhile)."""

    def __init__(self, key: str, upstream: str, model: str, *, client: Any = None,
                 wait: Optional[Callable[[float], Any]] = None) -> None:
        import httpx

        self._key, self._upstream, self._model = key, upstream.rstrip("/"), model
        self._closed = threading.Event()
        self._wait = wait or self._closed.wait
        self._errors = httpx.HTTPError
        self._client = client or httpx.Client(timeout=httpx.Timeout(READ_SECONDS, connect=CONNECT_SECONDS))
        #: What a session bears as its key (`renew`); None once its sessions ended (`revoke`), when nothing is answered.
        self.token: Optional[str] = secrets.token_urlsafe(32)
        #: Why the provider would refuse every further call, once it has refused one so (`REFUSED_CODES`).
        self.refusal: Optional[str] = None
        relay = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = SESSION_SECONDS

            def log_message(self, *args: Any) -> None:  # the server's own access log would go to stderr
                return

            def do_POST(self) -> None:
                relay.answer(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        # a short poll: `close` returns within it
        threading.Thread(target=self._server.serve_forever, args=(0.05,), name="prime-agent-key-relay",
                         daemon=True).start()

    @classmethod
    def of(cls, provider: str, model: str, environ: Mapping[str, str]) -> "KeyRelay":
        """Return a relay for a provider of `RELAYED`, its key read from `environ`."""
        key, upstream = provider_key(provider, environ)
        return cls(key, upstream, model)

    @property
    def base_url(self) -> str:
        """Return the address a session is given as the provider's, with its `/v1`."""
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def renew(self) -> str:
        """Return a new token for the sessions about to run: the one before it opens nothing from here on."""
        self.token = secrets.token_urlsafe(32)
        return self.token

    def revoke(self) -> None:
        """Answer no request until `renew`: a step's sessions ended, and what one of them left behind holds a token
        that opens nothing."""
        self.token = None

    def close(self) -> None:
        """Stop answering: the token opens nothing from here on, and no call waiting to be sent again is."""
        self._closed.set()
        self._server.shutdown()
        self._server.server_close()
        self._client.close()

    def refuse(self, handler: BaseHTTPRequestHandler, status: int, message: str) -> None:
        """Answer a request the relay does not send on."""
        logger.warning("Prime Agent relay: refused a request (%d: %s)", status, message)
        send(handler, status, error_body(message, "relay_refused"), "application/json")

    def answer(self, handler: BaseHTTPRequestHandler) -> None:
        """Answer one request: send it on to the provider when it is the session's call, refuse it otherwise."""
        handler.close_connection = True
        if handler.path.split("?", 1)[0] != PATH:
            return self.refuse(handler, 404, f"the relay answers a POST of {PATH} alone")
        bearer, token = (handler.headers.get("Authorization") or "").encode("utf-8", "replace"), self.token
        if token is None or not hmac.compare_digest(bearer, f"Bearer {token}".encode("utf-8")):
            return self.refuse(handler, 401, "the request does not bear the token of sessions that are running")
        if self.refusal is not None:
            return self.refuse(handler, 503, f"the provider refused an earlier call as it would this one "
                                             f"({self.refusal}): none is sent on")
        try:
            length = int(handler.headers.get("Content-Length") or "")
            if not 0 < length <= MAX_BODY:
                raise ValueError(length)
            body = handler.rfile.read(length)
            call = json.loads(body, object_pairs_hook=unique_members)
            model, background = call.get("model"), call.get("background")
        except (ValueError, AttributeError, OSError, RecursionError):
            return self.refuse(handler, 400, f"the request is no JSON object of a stated length up to {MAX_BODY} bytes")
        if model != self._model:
            return self.refuse(handler, 403, f"the relay serves the model {self._model!r} alone")
        if background:
            return self.refuse(handler, 400, "a call that goes on after its connection ends is not sent on")
        self.forward(handler, body)

    def forward(self, handler: BaseHTTPRequestHandler, body: bytes) -> None:
        """Send a call on with the provider's key and pass the answer back: a stream as it arrives, an error whole.
        Before any of an answer is passed on, a call the provider could not be reached for, or answered with one of
        `RETRIED_STATUSES` or a 5xx, is sent again up to `RETRIES` times, after the wait the provider names or one
        that doubles: Prime Agent sends a failed call once, where the other amenders' client sends it again. It is
        not sent again for a session that has gone, or once the relay closed: nobody would read the answer billed."""
        # as bytes: a header value of the session's that is no ASCII is sent on as it came
        headers = [*((name.encode("latin-1"), value.encode("latin-1")) for name, value in handler.headers.items()
                     if name.lower() not in NOT_FORWARDED),
                   (b"Authorization", f"Bearer {self._key}".encode("utf-8")), (b"Accept-Encoding", b"identity")]
        started = False
        call = {"method": "POST", "url": f"{self._upstream}/responses", "content": body, "headers": headers}
        for attempt in range(RETRIES + 1):
            try:
                with self._client.stream(**call) as answer:
                    if answer.status_code < 400:
                        started = True
                        return self.pass_stream(handler, answer)
                    error = answer.read()
                    code = error_code(error)
                    passing = answer.status_code in RETRIED_STATUSES or answer.status_code >= 500
                    if attempt == RETRIES or not passing or code in REFUSED_CODES:
                        started = True
                        return self.pass_error(handler, answer, error, code)
                    wait = named_wait(answer.headers, attempt)
            except self._errors as error:
                # the error's text is the client's, which may quote the request: its name alone is logged
                logger.warning("Prime Agent relay: a call to the provider failed (%s)", type(error).__name__)
                if started:
                    return  # part of the answer is with the session: it reads the rest as cut short
                if attempt == RETRIES:
                    try:
                        return send(handler, 502, error_body("the relay could not reach the provider",
                                                             "relay_upstream"), "application/json")
                    except OSError:
                        return
                wait = min(2.0 ** attempt, MAX_WAIT_SECONDS)
            except OSError:
                return  # the session went away, or stood still, before its answer ended
            if self._wait(wait) or gone(handler):
                return

    def pass_stream(self, handler: BaseHTTPRequestHandler, answer: Any) -> None:
        """Pass an answer on as it arrives, in chunks."""
        handler.send_response(answer.status_code)
        for name in ("content-type", "content-encoding", *PASSED_ON):
            if answer.headers.get(name):
                handler.send_header(name, answer.headers[name])
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        line = b""
        for chunk in answer.iter_raw():
            if chunk:
                # an answer may begin and then say, in an event, that the account's quota is spent
                *ended, line = (line + chunk).split(b"\n")
                for event in ended:
                    self.refusal = REFUSED_CODES.get(failure_code(event), self.refusal)
                line = line[-MAX_EVENT_LINE:]
                handler.wfile.write(b"%x\r\n%b\r\n" % (len(chunk), chunk))
        # the last chunk is sent only for an answer the provider ended: without it the session reads a cut
        handler.wfile.write(b"0\r\n\r\n")

    def pass_error(self, handler: BaseHTTPRequestHandler, answer: Any, error: bytes, code: Optional[str]) -> None:
        """Pass a provider's error on with the key masked, and keep why when it would refuse every further call."""
        logger.warning("Prime Agent relay: the provider answered a session's call with %d (%s)", answer.status_code,
                       code or "no code")
        if code in REFUSED_CODES:
            self.refusal = REFUSED_CODES[code]
        send(handler, answer.status_code, error.replace(self._key.encode("utf-8"), MASK),
             answer.headers.get("content-type", "application/octet-stream"),
             {name: answer.headers[name] for name in PASSED_ON if answer.headers.get(name)})


def error_body(message: str, kind: str) -> bytes:
    return json.dumps({"error": {"message": message, "type": kind}}).encode("utf-8")


def error_code(error: bytes) -> Optional[str]:
    """Return the code a provider's error body names, or None."""
    try:
        code = json.loads(error)["error"]["code"]
    except (ValueError, LookupError, TypeError):
        return None
    return code if isinstance(code, str) else None


def failure_code(line: bytes) -> Optional[str]:
    """Return the error code a stream's line names, if it is the data of an event that says the call failed
    (`FAILURE_EVENTS`); None for any other line, an answer's own text among them."""
    if not line.startswith(b"data:") or b'"code"' not in line:
        return None
    try:
        event = json.loads(line[len(b"data:"):])
        if event["type"] not in FAILURE_EVENTS:
            return None
        # `response.failed` holds the response and its error; `error` names its code itself, or in an `error` of its own
        holder = event["response"] if event["type"] == "response.failed" else event
        code = holder["code"] if isinstance(holder.get("code"), str) else holder["error"]["code"]
    except (ValueError, LookupError, TypeError, RecursionError):
        return None
    return code if isinstance(code, str) else None


def gone(handler: BaseHTTPRequestHandler) -> bool:
    """Return whether a session closed its connection while its call waited to be sent again."""
    try:
        readable, _, _ = select.select([handler.connection], [], [], 0)
        return bool(readable) and handler.connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


def named_wait(headers: Mapping[str, str], attempt: int) -> float:
    """Return the seconds to wait before a call is sent again: what the provider's answer names (in milliseconds,
    in seconds or as a date), else a wait that doubles, and `MAX_WAIT_SECONDS` at most."""
    named = [headers.get("retry-after-ms"), headers.get("retry-after")]
    for value, scale in zip(named, (0.001, 1.0)):
        try:
            seconds = float(value or "") * scale
        except ValueError:
            continue
        if math.isfinite(seconds):
            return min(max(seconds, 0.0), MAX_WAIT_SECONDS)
    try:
        return min(max(parsedate_to_datetime(named[1] or "").timestamp() - time.time(), 0.0), MAX_WAIT_SECONDS)
    except (ValueError, TypeError):
        return min(2.0 ** attempt, MAX_WAIT_SECONDS)


def provider_key(provider: str, environ: Mapping[str, str]) -> Tuple[str, str]:
    """Return a relayed provider's key, read from `environ`, and its API's address; refuse (`RelayUnavailable`) a
    provider no relay stands in for, and a key that is unset."""
    if provider not in RELAYED:
        raise RelayUnavailable(f"no relay stands in for the provider {provider!r}: it is one of "
                               f"{', '.join(sorted(RELAYED))}")
    variable, upstream = RELAYED[provider]
    key = (environ.get(variable) or "").strip()
    if not key:
        raise RelayUnavailable(f"{variable} is unset: the Prime Agent sessions' calls to {provider} need it")
    if not key.isascii() or not key.isprintable() or " " in key:
        # two keys on two lines, say: sent on, the client would refuse the header and quote it
        raise RelayUnavailable(f"{variable} is no key: it holds a space, a line break or a character that is not ASCII")
    return key, upstream


def unique_members(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """Return a JSON object's members, refusing one that names a member twice: which of the two a reader takes is the
    reader's choice, and the relay's check must be of what the provider reads."""
    members = dict(pairs)
    if len(members) != len(pairs):
        raise ValueError("a JSON object names a member twice")
    return members


def send(handler: BaseHTTPRequestHandler, status: int, body: bytes, kind: str,
         headers: Optional[Mapping[str, str]] = None) -> None:
    """Send a whole answer and close the connection."""
    handler.send_response(status)
    handler.send_header("Content-Type", kind)
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)


__all__ = ["KeyRelay", "NOT_FORWARDED", "MASK", "MAX_BODY", "PATH", "RELAYED", "RelayUnavailable", "provider_key"]
