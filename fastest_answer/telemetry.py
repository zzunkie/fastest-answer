"""Sentry instrumentation for sentry-sdk 3.x streamed spans.

Three layers decide what leaves the process:
1. the tracer only writes fixed codes, integers, move strings and SQL queries;
2. `scrub_span` rebuilds every span from an allowlist (before_send_span);
3. `GuardedTransport` audits the finished envelope and drops it on any mismatch.

Layer 3 exists because before_send_span cannot drop a span, and the SDK keeps
the original span when the hook raises.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

RELEASE = "fastest-answer@1"
ENVIRONMENT = "demo"
CODE = re.compile(r"[a-z][a-z0-9_.]{0,39}")
HEX32, HEX16 = re.compile(r"[0-9a-f]{32}"), re.compile(r"[0-9a-f]{16}")
MOVES = re.compile(r"[UDLR]{1,200}")
SQL = re.compile(r"""[\w\s.,;:()*'"`=<>!+\-/%|&\[\]]{1,2000}""")  # no @, so no mail address

_ROLES = ("fast", "verified", "explorer", "coordinator")
_TOOLS = ("submit_route", "check_route", "cheapest_leg", "submit_query", "run_query", "column_values", "gate")
_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6", "scripted")
_ERRORS = (
    "timeout", "rate_limited", "auth", "connection", "api_status",
    "refusal", "bad_output", "no_answer", "internal", "tool_error",
)
_PROBLEMS = ("none", "bad_format", "illegal_move", "missed_checkpoint", "missed_goal",
             "sql_error", "wrong_columns", "no_rows")
_RESULTS = ("optimal", "longer", "correct", "wrong", "invalid", "unknown", "abstain")
_STATES = ("answered", "cancelled", "error")
_OPS = ("gen_ai.invoke_agent", "gen_ai.chat", "gen_ai.execute_tool", "race.decision")


def _in(*values):
    return lambda v: isinstance(v, str) and v in values


def _int(v):
    return type(v) is int and 0 <= v <= 10**9


def _sec(v):
    return type(v) in (int, float) and 0 <= v <= 86_400


def _like(pattern):
    return lambda v: isinstance(v, str) and re.fullmatch(pattern, v) is not None


NAMES = (
    {"select answer"}
    | {f"invoke_agent {r}" for r in _ROLES}
    | {f"chat {m}" for m in _MODELS}
    | {f"execute_tool {t}" for t in _TOOLS}
)
JSON_KEYS = {
    "moves": lambda v: isinstance(v, str) and MOVES.fullmatch(v) is not None,
    "sql": lambda v: isinstance(v, str) and SQL.fullmatch(v) is not None,
    "problem": _in(*_PROBLEMS),
    "error": _in("unknown_tool", "bad_input", "unreachable", "sql_error", "unknown_column"),
    "accepted": lambda v: v is True,
    **{k: lambda v: type(v) is int and -999 <= v <= 9999
       for k in ("rows", "columns", "cost", "from_row", "from_col", "to_row", "to_col")},
}


def safe_json(value: dict) -> str:
    """Tool input or output as JSON, keeping only known keys with known value shapes."""
    return json.dumps({k: v for k, v in value.items() if k in JSON_KEYS and JSON_KEYS[k](v)}, sort_keys=True)


def _json_ok(v) -> bool:
    try:
        data = json.loads(v)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and safe_json(data) == v


ALLOWED = {
    # written by the SDK
    "sentry.op": _in(*_OPS),
    "sentry.origin": _in("manual"),
    "sentry.platform": _in("python"),
    "sentry.trace_lifecycle": _in("stream"),
    "sentry.segment.id": lambda v: isinstance(v, str) and HEX16.fullmatch(v) is not None,
    "sentry.segment.name": _in(*NAMES),
    "sentry.segment.name.source": _in("custom"),
    "sentry.sdk.name": _in("sentry.python"),
    "sentry.sdk.version": _like(r"\d+\.\d+\.\d+"),
    "sentry.release": _in(RELEASE),
    "sentry.environment": _in(ENVIRONMENT),
    # agent, model and tool fields
    "gen_ai.operation.name": _in("invoke_agent", "chat", "execute_tool"),
    "gen_ai.agent.name": _in(*_ROLES),
    "gen_ai.provider.name": _in("anthropic", "scripted"),
    "gen_ai.request.model": _in(*_MODELS),
    "gen_ai.response.model": _in(*_MODELS),
    "gen_ai.response.streaming": lambda v: type(v) is bool,
    "gen_ai.response.time_to_first_chunk": _sec,
    "gen_ai.usage.input_tokens": _int,
    "gen_ai.usage.output_tokens": _int,
    "gen_ai.usage.total_tokens": _int,
    "gen_ai.conversation.id": _like(r"map-\d{2,3}-rep-\d"),
    "gen_ai.tool.name": _in(*_TOOLS),
    "gen_ai.tool.call.arguments": _json_ok,
    "gen_ai.tool.call.result": _json_ok,
    "error.type": _in(*_ERRORS),
    # race fields
    "race.map": _int,
    "race.rep": _int,
    "race.level": _in("easy", "medium", "hard", "small", "sql"),
    "race.policy": _in("first_arrival", "first_verified", "wait_all", "majority", "solo", "solo_retry", "fast_retry"),
    "race.cancel": _in("drain", "abort"),
    "race.result": _in(*_RESULTS),
    "race.state": _in(*_STATES),
    "race.winner": _in("fast", "verified", "explorer", "none"),
    "race.call_status": _in("ok", "cancelled", "error"),
    "race.decided_ms": _int,
    "race.overrun_ms": _int,
    "race.wasted_tokens": _int,
    "race.attempts": _int,
    "race.usage_final": lambda v: type(v) is bool,
}


def scrub_span(span, hint=None):
    """before_send_span: rebuild name and attributes. Never raises, never returns None."""
    try:
        name = span.get("name")
        attrs = {k: v for k, v in (span.get("attributes") or {}).items() if k in ALLOWED and ALLOWED[k](v)}
        return {**span, "name": name if name in NAMES else "redacted", "attributes": attrs}
    except Exception:
        return {"name": "redacted", "attributes": {}}


_HEADER = {"sent_at", "trace"}
_TRACE_HEADER = {
    "trace_id": lambda v: HEX32.fullmatch(v) is not None,
    "sample_rand": _like(r"\d\.\d{1,20}"),
    "sample_rate": _like(r"\d(\.\d+)?"),
    "sampled": _in("true"),
    "public_key": _like(r"[0-9a-z]{1,64}"),
    "org_id": _like(r"\d{1,20}"),
    "transaction": _in(*NAMES),
    "release": _in(RELEASE),
    "environment": _in(ENVIRONMENT),
}
_SPAN = {"trace_id", "span_id", "parent_span_id", "name", "status", "is_segment", "start_timestamp",
         "end_timestamp", "attributes"}


def audit(headers: dict, items: list[tuple[str, dict]]) -> list[str]:
    """Problems found in an envelope. Reports field names only, never values."""
    bad = [f"header:{k}" for k in headers if k not in _HEADER]
    for k, v in (headers.get("trace") or {}).items():
        if k not in _TRACE_HEADER or not _TRACE_HEADER[k](str(v)):
            bad.append(f"trace:{k}")
    for kind, payload in items:
        if kind != "span" or not isinstance(payload, dict) or set(payload) != {"version", "items"}:
            bad.append(f"item:{kind}")
            continue
        for span in payload["items"]:
            bad += [f"span:{k}" for k in span if k not in _SPAN]
            if span.get("name") not in NAMES:
                bad.append("span:name")
            if not HEX32.fullmatch(span.get("trace_id", "")) or not HEX16.fullmatch(span.get("span_id", "")):
                bad.append("span:id")
            for k, wrapped in (span.get("attributes") or {}).items():
                if k not in ALLOWED or not ALLOWED[k](wrapped.get("value")):
                    bad.append(f"attr:{k}")
    return bad


def _envelope_parts(envelope):
    items = []
    for item in envelope.items:
        payload = item.payload.json
        if payload is None:
            payload = json.loads(item.get_bytes())
        items.append((item.headers.get("type"), payload))
    return envelope.headers, items


class Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.sent = self.blocked = self.lost = self.tracer_errors = 0
        self.reasons: set[str] = set()

    def add(self, name, n=1):
        with self.lock:
            setattr(self, name, getattr(self, name) + n)


def _guarded(base):
    """A transport class that audits before handing an envelope to `base`."""

    class Guarded(base):
        def __init__(self, options=None):
            super().__init__(options)
            self.counters = Counters()

        def capture_envelope(self, envelope):
            try:
                headers, items = _envelope_parts(envelope)
                bad = audit(headers, items)
            except Exception:
                bad = ["unreadable"]
            if bad:
                self.counters.add("blocked")
                self.counters.reasons.update(bad)
                return
            super().capture_envelope(envelope)

    return Guarded


def make_transport(memory: bool):
    from sentry_sdk.transport import HttpTransport, Transport

    if memory:
        return _guarded_memory(Transport)

    class Http(_guarded(HttpTransport)):
        def _handle_response(self, response, envelope=None):
            n = sum(i.headers.get("item_count", 0) for i in envelope.items) if envelope else 0
            self.counters.add("sent" if 200 <= response.status < 300 else "lost", n)
            super()._handle_response(response=response, envelope=envelope)

        def _handle_request_error(self, envelope=None, loss_reason="network"):
            self.counters.add("lost", sum(i.headers.get("item_count", 0) for i in envelope.items) if envelope else 0)
            super()._handle_request_error(envelope=envelope, loss_reason=loss_reason)

        def on_dropped_event(self, reason):
            self.counters.reasons.add("dropped")

    return Http


def _guarded_memory(transport):
    class Store(transport):
        def capture_envelope(self, envelope):
            headers, items = _envelope_parts(envelope)
            self.envelopes.append(json.loads(json.dumps([dict(headers), items])))
            self.counters.add("sent", sum(len(p["items"]) for _, p in items))

    class GuardedStore(_guarded(Store)):
        def __init__(self, options=None):
            super().__init__(options)
            self.envelopes = []

    return GuardedStore


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def send_allowed(model_name: str, dsn: str) -> bool:
    """Scripted runs stay on loopback; real runs go to Sentry's own ingest hosts."""
    host = urlsplit(dsn).hostname or ""
    if host in LOOPBACK:
        return True
    return model_name != "scripted" and (host == "sentry.io" or host.endswith(".sentry.io"))


class NullTracer:
    """Used when tracing is off. Every hook is a no-op."""

    def race(self, **_):
        return self

    def finish(self, record):
        return ""

    def flush(self):
        return None

    def __getattr__(self, name):
        return lambda *a, **k: None


class SentryTracer:
    def __init__(self, model_name: str, dsn: str | None = None):
        """`dsn=None` keeps envelopes in memory. A real DSN comes from the environment only."""
        os.environ["SENTRY_AGENT_HINTS"] = "0"
        import sentry_sdk

        if sentry_sdk.VERSION.split(".")[0] != "3":
            raise RuntimeError("sentry-sdk 3.x required")
        if dsn and not send_allowed(model_name, dsn):
            raise RuntimeError("scripted runs and unknown hosts are not sent")
        self.sdk = sentry_sdk
        sentry_sdk.init(
            dsn=dsn or "http://public@127.0.0.1/1",
            transport=make_transport(memory=dsn is None),
            traces_sample_rate=1.0,
            release=RELEASE,
            environment=ENVIRONMENT,
            server_name="demo",
            default_integrations=False,
            auto_enabling_integrations=False,
            auto_session_tracking=False,
            send_client_reports=False,
            spotlight=False,
            data_collection={
                "user_info": False,
                "gen_ai": {"inputs": False, "outputs": False},
                "stack_frame_variables": False,
                "http_bodies": [],
            },
            before_send=lambda event, hint: None,
            before_send_log=lambda log, hint: None,
            before_send_metric=lambda metric, hint: None,
            before_send_span=scrub_span,
        )
        self.transport = sentry_sdk.get_client().transport
        self.counters = self.transport.counters

    def race(self, **kw):
        return RaceTrace(self, **kw)

    def flush(self, timeout: float = 30.0):
        self.sdk.flush(timeout=timeout)
        return self.counters


def _quiet(fn):
    """Tracing problems are counted. They never change a race."""

    def wrapped(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception:
            self.tracer.counters.add("tracer_errors")
            return None

    return wrapped


class RaceTrace:
    """One trace per race. Spans open and close while the agents run.

    Start and end times come from the race clock, so the trace and the replay
    file show the same milliseconds.
    """

    def __init__(self, tracer: SentryTracer, *, map_id, rep, level, arm):
        self.tracer, self.zero, self.root = tracer, datetime.now(timezone.utc), None
        self.conversation = f"map-{map_id:02d}-rep-{rep}"
        self.common = {
            "gen_ai.conversation.id": self.conversation,
            "race.map": map_id, "race.rep": rep, "race.level": level,
            "race.policy": arm.policy, "race.cancel": arm.cancel,
        }
        self._open_root()

    def _at(self, ms: float):
        return self.zero + timedelta(milliseconds=ms)

    @_quiet
    def _open_root(self):
        from sentry_sdk.traces import new_trace

        with self.tracer.sdk.new_scope():
            new_trace()
            self.root = self._start("invoke_agent coordinator", "gen_ai.invoke_agent", None, 0.0, {
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "coordinator"})

    def _start(self, name, op, parent, ms, attrs):
        return self.tracer.sdk.start_span(
            name=name, parent_span=parent, active=False, start_timestamp=self._at(ms),
            attributes={"sentry.op": op, **self.common, **attrs},
        )

    @_quiet
    def agent(self, role, ms):
        return self._start(f"invoke_agent {role}", "gen_ai.invoke_agent", self.root, ms,
                           {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": role})

    @_quiet
    def end_agent(self, span, row, aborted):
        # Which answer was selected is on the decision span; it is not known yet here.
        span.set_attribute("race.state", row.state if row.state in ("error", "cancelled") else "answered")
        if row.error:
            span.status = "error"
            span.set_attribute("error.type", row.error)
        span.end(self._at(row.end))

    @_quiet
    def chat(self, parent, model, ms):
        return self._start(f"chat {model.name}", "gen_ai.chat", parent, ms, {
            "gen_ai.operation.name": "chat", "gen_ai.provider.name": model.provider,
            "gen_ai.request.model": model.name, "gen_ai.response.model": model.name,
            "gen_ai.response.streaming": True})

    @_quiet
    def end_chat(self, span, model, usage, step):
        span.set_attributes({
            "gen_ai.usage.input_tokens": usage.inp, "gen_ai.usage.output_tokens": usage.out,
            "gen_ai.usage.total_tokens": usage.inp + usage.out,
            "race.usage_final": usage.final, "race.call_status": step["status"]})
        if usage.first_chunk is not None:
            span.set_attribute("gen_ai.response.time_to_first_chunk", round(usage.first_chunk, 4))
        if step["status"] == "error":
            span.status = "error"
        span.end(self._at(step["b"]))

    @_quiet
    def tool(self, parent, name, ms):
        name = name if name in _TOOLS else "submit_route"
        return self._start(f"execute_tool {name}", "gen_ai.execute_tool", parent, ms,
                           {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name})

    @_quiet
    def end_tool(self, span, args, result, ms):
        span.set_attributes({"gen_ai.tool.call.arguments": safe_json(args),
                             "gen_ai.tool.call.result": safe_json(result)})
        if "error" in result:
            span.status = "error"
            span.set_attribute("error.type", "tool_error")
        span.end(self._at(ms))

    @_quiet
    def decision(self, ms):
        return self._start("select answer", "race.decision", self.root, ms, {})

    @_quiet
    def end_decision(self, span, ms, winner):
        span.set_attribute("race.winner", winner)
        span.end(self._at(ms))

    def finish(self, record) -> str:
        self._finish(record)
        return self.root.trace_id if self.root is not None else ""

    @_quiet
    def _finish(self, record):
        winner = next((r["role"] for r in record["rows"] if r["state"] == "selected"), "none")
        self.root.set_attributes({
            "race.result": record["result"], "race.winner": winner,
            "race.decided_ms": round(record["decided"]), "race.overrun_ms": round(record["overrun"]),
            "race.wasted_tokens": record["waste"], "race.attempts": record["attempts"]})
        self.root.end(self._at(record["released"]))
