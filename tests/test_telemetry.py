import gzip
import json
import logging
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import sentry_sdk
from conftest import BEST, play, standard

from fastest_answer import telemetry
from fastest_answer.telemetry import ALLOWED, SentryTracer, audit, safe_json, scrub_span, send_allowed


@pytest.fixture
def tracer():
    t = SentryTracer("scripted")
    yield t
    sentry_sdk.get_client().close()


def spans(tracer):
    tracer.flush(5)
    return [s for _, items in tracer.transport.envelopes for _, p in items for s in p["items"]]


def attr(span, key):
    return span["attributes"].get(key, {}).get("value")


def test_sdk_3_has_no_transaction_filter():
    # A before_send_transaction filter written for 2.x would silently never run.
    from sentry_sdk.consts import DEFAULT_OPTIONS

    assert sentry_sdk.VERSION.startswith("3.")
    assert "before_send_transaction" not in DEFAULT_OPTIONS and "before_send_span" in DEFAULT_OPTIONS
    assert not hasattr(sentry_sdk, "start_transaction")


def test_span_tree_covers_agents_models_tools_and_tokens(tracer):
    run = play("wait_all", tracer=tracer)
    got = spans(tracer)
    by_id = {s["span_id"]: s for s in got}
    root = next(s for s in got if s["is_segment"])
    assert root["name"] == "invoke_agent coordinator" and root["trace_id"] == run["trace"]
    assert {s["trace_id"] for s in got} == {run["trace"]}
    for s in got:
        parent = by_id.get(s.get("parent_span_id"))
        if attr(s, "sentry.op") == "gen_ai.chat":
            assert attr(parent, "sentry.op") == "gen_ai.invoke_agent"
            assert attr(s, "gen_ai.operation.name") == "chat" and attr(s, "gen_ai.response.model") == "scripted"
        if s["name"].startswith("invoke_agent ") and s is not root:
            assert parent is root
    chats = [s for s in got if attr(s, "sentry.op") == "gen_ai.chat"]
    assert sum(attr(s, "gen_ai.usage.input_tokens") for s in chats) == run["inp"]
    assert sum(attr(s, "gen_ai.usage.output_tokens") for s in chats) == run["out"]
    tools = {attr(s, "gen_ai.tool.name") for s in got if attr(s, "sentry.op") == "gen_ai.execute_tool"}
    assert tools == {"submit_route", "check_route", "cheapest_leg"}


def test_losing_calls_reach_past_the_decision_only_with_drain(tracer):
    past = {}
    for cancel in ("drain", "abort"):
        run = play("first_arrival", cancel, tracer=tracer)
        got = [s for s in spans(tracer) if s["trace_id"] == run["trace"]]
        end = next(s["end_timestamp"] for s in got if s["name"] == "select answer")
        past[cancel] = [round((s["end_timestamp"] - end) * 1000) for s in got
                        if attr(s, "sentry.op") == "gen_ai.chat" and s["end_timestamp"] > end + 1e-4]
    assert sorted(past["drain"]) == [50, 100] and past["abort"] == []


def test_span_times_equal_the_replay_times(tracer):
    run = play("first_verified", tracer=tracer)
    got = spans(tracer)
    root = next(s for s in got if s["is_segment"])
    chats = sorted(round((s["end_timestamp"] - root["start_timestamp"]) * 1000) for s in got
                   if attr(s, "sentry.op") == "gen_ai.chat")
    assert chats == sorted(round(x["b"]) for r in run["rows"] for x in r["steps"] if x["kind"] == "chat")


def test_aborted_call_is_marked_and_keeps_its_input_tokens(tracer):
    play("first_arrival", "abort", tracer=tracer)
    cut = [s for s in spans(tracer) if attr(s, "race.call_status") == "cancelled"]
    assert len(cut) == 2
    assert all(attr(s, "race.usage_final") is False and attr(s, "gen_ai.usage.input_tokens") == 100 for s in cut)


def test_failed_agent_has_error_status_and_a_fixed_code(tracer):
    play("wait_all", model=standard(explorer=[("crash", "secret detail", 50, 100, 10)]), tracer=tracer)
    failed = [s for s in spans(tracer) if s["status"] == "error"]
    assert {s["name"] for s in failed} == {"invoke_agent explorer", "chat scripted"}
    assert {attr(s, "error.type") for s in failed} == {"internal", None}


def test_races_on_one_map_share_a_conversation_and_have_separate_traces(tracer):
    a = play("first_arrival", tracer=tracer, map_id=7)
    b = play("wait_all", tracer=tracer, map_id=7)
    got = spans(tracer)
    assert a["trace"] != b["trace"]
    assert {attr(s, "gen_ai.conversation.id") for s in got} == {"map-07-rep-0"}


def test_envelopes_hold_no_arguments_paths_host_or_prompt(tracer):
    play("wait_all", tracer=tracer)
    text = json.dumps(tracer.transport.envelopes) if spans(tracer) else ""
    assert text
    for planted in (*sys.argv, os.path.expanduser("~"), os.uname().nodename, "You plan a route", "MainThread",
                    "command_args", "thread."):
        if len(planted) > 3:
            assert planted not in text


def test_raw_sdk_span_would_carry_process_arguments():
    # The reason for the allowlist: without a hook the segment span includes sys.argv.
    class Keep(telemetry.make_transport(memory=True)):
        def capture_envelope(self, envelope):
            self.envelopes.append(envelope.items[0].payload.json)

    sentry_sdk.init(dsn="http://public@127.0.0.1/1", transport=Keep, traces_sample_rate=1.0,
                    default_integrations=False, auto_enabling_integrations=False)
    with sentry_sdk.start_span(name="plain"):
        pass
    sentry_sdk.flush(5)
    raw = sentry_sdk.get_client().transport.envelopes[0]["items"][0]["attributes"]
    sentry_sdk.get_client().close()
    assert "process.command_args" in raw and "process.command_args" not in ALLOWED


def poisoned():
    mail = "someone" + "@" + "example.com"
    return {
        "name": f"invoke_agent {mail}",
        "status": "ok",
        "attributes": {
            "sentry.op": "gen_ai.chat",
            "gen_ai.request.model": "scripted; CANARY",
            "gen_ai.input.messages": "CANARY prompt",
            "gen_ai.usage.input_tokens": True,
            "gen_ai.usage.output_tokens": -1,
            "gen_ai.conversation.id": mail,
            "gen_ai.tool.call.arguments": json.dumps({"moves": BEST, "note": "CANARY"}),
            "user.email": mail,
            "process.command_args": ["/home/" + "someone/run.py"],
            "race.map": 3,
        },
    }


def test_scrub_keeps_only_allowlisted_values():
    out = scrub_span(poisoned())
    assert out["name"] == "redacted"
    assert out["attributes"] == {"sentry.op": "gen_ai.chat", "race.map": 3}


@pytest.mark.parametrize("broken", [None, 5, {"attributes": 7}, {"name": [], "attributes": {}}])
def test_scrub_never_raises_because_the_sdk_would_send_the_original(broken):
    out = scrub_span(broken)
    assert out["name"] == "redacted" and out["attributes"] == {}


@pytest.mark.parametrize(
    "value, kept",
    [
        ({"moves": BEST}, {"moves": BEST}),
        ({"moves": "go to 5th street"}, {}),
        ({"problem": "missed_checkpoint", "cost": 9, "note": "x"}, {"problem": "missed_checkpoint", "cost": 9}),
        ({"accepted": 1, "error": "Traceback"}, {}),
    ],
)
def test_tool_payloads_keep_known_keys_with_known_shapes(value, kept):
    assert json.loads(safe_json(value)) == kept


GOOD = {
    "trace_id": "a" * 32, "span_id": "b" * 16, "name": "select answer", "status": "ok", "is_segment": False,
    "start_timestamp": 1.0, "end_timestamp": 2.0, "attributes": {"race.map": {"value": 1, "type": "integer"}},
}
HEAD = {"sent_at": "now", "trace": {"trace_id": "a" * 32, "release": telemetry.RELEASE, "environment": "demo"}}


def envelope(**change):
    return [("span", {"version": 2, "items": [{**GOOD, **change}]})]


def test_audit_accepts_a_clean_envelope():
    assert audit(HEAD, envelope()) == []


@pytest.mark.parametrize(
    "headers, items, code",
    [
        ({**HEAD, "dsn": "x"}, envelope(), "header:dsn"),
        ({"trace": {**HEAD["trace"], "release": "0" * 40}}, envelope(), "trace:release"),
        ({"trace": {**HEAD["trace"], "user_id": "CANARY"}}, envelope(), "trace:user_id"),
        (HEAD, [("event", {"message": "CANARY"})], "item:event"),
        (HEAD, [("client_report", {})], "item:client_report"),
        (HEAD, envelope(name="CANARY"), "span:name"),
        (HEAD, envelope(links=[]), "span:links"),
        (HEAD, envelope(span_id="CANARY"), "span:id"),
        (HEAD, envelope(attributes={"user.email": {"value": "CANARY"}}), "attr:user.email"),
    ],
)
def test_audit_names_the_field_and_never_its_value(headers, items, code):
    found = audit(headers, items)
    assert code in found and "CANARY" not in str(found)


def test_transport_blocks_what_the_hook_misses(tracer, monkeypatch):
    sentry_sdk.get_client().options["before_send_span"] = None
    with sentry_sdk.start_span(name="CANARY"):
        pass
    counters = tracer.flush(5)
    assert counters.blocked == 1 and tracer.transport.envelopes == []
    assert "span:name" in counters.reasons


def test_errors_and_logs_are_not_sent(tracer):
    sentry_sdk.capture_exception(ValueError("CANARY"))
    sentry_sdk.capture_message("CANARY")
    logging.getLogger("x").error("CANARY")
    tracer.flush(5)
    assert tracer.transport.envelopes == []


def test_tracing_failure_does_not_change_the_race(tracer, monkeypatch):
    clean = play("first_verified")

    def broken(*a, **k):
        raise RuntimeError("sdk down")

    monkeypatch.setattr(tracer.sdk, "start_span", broken)
    run = play("first_verified", tracer=tracer)
    assert (run["result"], run["decided"], run["waste"]) == (clean["result"], clean["decided"], clean["waste"])
    assert tracer.counters.tracer_errors > 0 and run["trace"] == ""


DSN = "https://" + "0" * 32 + "@o1.ingest."


@pytest.mark.parametrize(
    "model, dsn, ok",
    [
        ("scripted", "http://public@127.0.0.1/1", True),
        ("scripted", DSN + "us.sentry.io/1", False),
        ("claude-haiku-5-5", DSN + "us.sentry.io/1", True),
        ("claude-haiku-5-5", DSN + "sentry.io.example/1", False),
        ("claude-haiku-5-5", "https://k@" + "evilsentry.io/1", False),
    ],
)
def test_scripted_runs_stay_local_and_only_sentry_hosts_receive_real_ones(model, dsn, ok):
    assert send_allowed(model, dsn) is ok
    if not ok:
        with pytest.raises(RuntimeError) as err:
            SentryTracer(model, dsn)
        assert "ingest" not in str(err.value)


class Ingest(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.got.append(gzip.decompress(body) if self.headers.get("Content-Encoding") == "gzip" else body)
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *a):
        pass


@pytest.fixture
def ingest():
    server = HTTPServer(("127.0.0.1", 0), Ingest)
    server.got, server.status = [], 200
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_http_mode_sends_audited_spans_over_the_wire(ingest):
    t = SentryTracer("scripted", f"http://public@127.0.0.1:{ingest.server_port}/1")
    run = play("first_verified", tracer=t)
    counters = t.flush(10)
    sentry_sdk.get_client().close()
    header, item_header, payload = [json.loads(x) for x in ingest.got[0].split(b"\n") if x][:3]
    assert len(ingest.got) == 1 and item_header["type"] == "span"
    assert header["trace"]["trace_id"] == run["trace"]
    assert counters.sent == item_header["item_count"] == len(payload["items"]) > 10
    assert audit(header, [("span", payload)]) == []
    assert (counters.lost, counters.blocked) == (0, 0)


@pytest.mark.parametrize("status", [429, 500])
def test_rejected_or_failed_delivery_is_counted_as_lost(ingest, status):
    ingest.status = status
    t = SentryTracer("scripted", f"http://public@127.0.0.1:{ingest.server_port}/1")
    run = play("first_verified", tracer=t)
    counters = t.flush(10)
    sentry_sdk.get_client().close()
    assert run["result"] == "optimal"
    assert counters.sent == 0 and counters.lost > 10


def test_unreachable_sentry_is_counted_as_lost(ingest):
    port = ingest.server_port
    ingest.shutdown()
    ingest.server_close()
    t = SentryTracer("scripted", f"http://public@127.0.0.1:{port}/1")
    play("first_verified", tracer=t)
    counters = t.flush(10)
    sentry_sdk.get_client().close()
    assert counters.sent == 0 and counters.lost > 10


SECRETS = [re.compile(p) for p in (
    r"https?://[0-9a-f]{16,}@", r"/(?:Users|home)/[a-z]", r"[\w.+-]+@[\w-]+\.(?:com|net|io|dev)\b",
    r"\b(?:sk-ant|sntrys)[-_][A-Za-z0-9]{8,}")]


def test_public_files_hold_no_secret_like_text():
    root = Path(__file__).resolve().parents[1]
    files = [p for p in root.rglob("*") if p.suffix in (".py", ".md", ".html", ".toml", ".jsonl")
             and not {"runs", ".venv", "__pycache__"} & set(p.parts)]
    assert len(files) > 10
    hits = [(p.name, rx.pattern) for p in files for rx in SECRETS if rx.search(p.read_text(encoding="utf-8"))]
    assert hits == []
