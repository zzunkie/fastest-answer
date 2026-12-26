"""The real Anthropic SDK against a loopback server. No request leaves this machine."""

import asyncio
import json

import anthropic
import pytest
from conftest import BEST, SHORT, TINY, row

from fastest_answer.models import ClaudeModel, ModelFailure, Usage, usd
from fastest_answer.race import Arm, race
from fastest_answer.report import check


def sse(kind, **data):
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()


def events(tool, args, inp=500, out=40, stop="tool_use"):
    yield sse("message_start", message=dict(
        id="msg_1", type="message", role="assistant", model="claude-haiku-5-5", content=[], stop_reason=None,
        stop_sequence=None, usage=dict(input_tokens=inp, output_tokens=2)))
    yield sse("content_block_start", index=0,
              content_block=dict(type="tool_use", id="toolu_1", name=tool, input={}))
    for i in range(0, len(args), 8):
        yield sse("content_block_delta", index=0, delta=dict(type="input_json_delta", partial_json=args[i:i + 8]))
    yield sse("content_block_stop", index=0)
    yield sse("message_delta", delta=dict(stop_reason=stop, stop_sequence=None), usage=dict(output_tokens=out))
    yield sse("message_stop")


class Api:
    """`script(body)` returns (status, chunks, seconds between chunks)."""

    def __init__(self, script):
        self.script, self.bodies, self.closed_early = script, [], 0

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            size = next(int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length"))
            body = json.loads(await reader.readexactly(size))
            self.bodies.append(body)
            status, chunks, gap = self.script(body)
            kind = "text/event-stream" if status == 200 else "application/json"
            writer.write(f"HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\nconnection: close\r\n\r\n".encode())
            for chunk in chunks:
                writer.write(chunk)
                await writer.drain()
                if gap:
                    try:  # a read that returns means the client hung up
                        await asyncio.wait_for(reader.read(1), gap)
                        self.closed_early += 1
                        return
                    except TimeoutError:
                        pass
        except (ConnectionError, asyncio.IncompleteReadError):
            self.closed_early += 1
        finally:
            writer.close()


def with_api(script, use, timeout=5.0):
    async def main():
        api = Api(script)
        server = await asyncio.start_server(api.handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        client = anthropic.AsyncAnthropic(api_key="test", base_url=f"http://127.0.0.1:{port}", max_retries=0,
                                          timeout=timeout)
        try:
            result = await use(ClaudeModel("claude-haiku-5-5", client))
            await asyncio.sleep(0.05)
            return result, api
        finally:
            await client.close()
            server.close()

    return asyncio.run(main())


def ask(model, usage):
    return model.turn("fast", TINY, "s", [], [{"role": "user", "content": "x"}], usage, "submit_route")


def test_stream_gives_tool_call_and_final_usage():
    usage = Usage()
    turn, api = with_api(lambda b: (200, events("submit_route", json.dumps({"moves": BEST})), 0),
                         lambda model: ask(model, usage))
    assert turn.calls[0].args == {"moves": BEST}
    assert (usage.inp, usage.out, usage.final) == (500, 40, True) and usage.first_chunk is not None
    body = api.bodies[0]
    assert body["stream"] is True and body["model"] == "claude-haiku-5-5"
    assert body["tool_choice"] == {"type": "tool", "name": "submit_route"}
    assert not {"temperature", "top_p", "top_k"} & set(body)


@pytest.mark.parametrize(
    "status, code", [(401, "auth"), (403, "auth"), (429, "rate_limited"), (500, "api_status"), (529, "api_status")])
def test_api_errors_become_fixed_codes(status, code):
    error = json.dumps({"type": "error", "error": {"type": "x", "message": "CANARY"}}).encode()

    async def use(model):
        with pytest.raises(ModelFailure) as err:
            await ask(model, Usage())
        return err.value

    failure, api = with_api(lambda b: (status, [error], 0), use)
    assert failure.code == code and "CANARY" not in str(failure) and failure.__cause__ is None
    assert len(api.bodies) == 1  # no hidden retry


@pytest.mark.parametrize("stop, code", [("max_tokens", "bad_output"), ("refusal", "refusal")])
def test_unusable_stop_reasons_run_no_tool(stop, code):
    async def use(model):
        with pytest.raises(ModelFailure) as err:
            await ask(model, Usage())
        return err.value.code

    got, _ = with_api(lambda b: (200, events("submit_route", '{"moves": "RR"}', stop=stop), 0), use)
    assert got == code


def race_script(body):
    names = {t["name"] for t in body["tools"]}
    if names == {"submit_route"}:
        return 200, events("submit_route", json.dumps({"moves": SHORT})), 0
    return 200, events("submit_route", json.dumps({"moves": BEST})), 0.05


@pytest.mark.parametrize("cancel", ["drain", "abort"])
def test_abort_hangs_up_on_the_server_and_drain_does_not(cancel):
    run, api = with_api(race_script, lambda model: race(TINY, Arm("first_arrival", cancel), model))
    assert row(run, "fast")["state"] == "selected" and run["result"] == "invalid"
    assert check(run) == []
    if cancel == "abort":
        assert api.closed_early == 2 and run["overrun"] < 100 and run["partial_calls"] == 2
        assert all(row(run, r)["steps"][0]["inp"] in (0, 500) for r in ("verified", "explorer"))
    else:
        assert api.closed_early == 0 and run["overrun"] > 100 and run["partial_calls"] == 0


def test_second_turn_replays_the_first_answer_unchanged():
    def script(body):
        first = len(body["messages"]) == 1 and len(body["tools"]) == 2 and body["tools"][0]["name"] == "check_route"
        tool = "check_route" if first else "submit_route"
        return 200, events(tool, json.dumps({"moves": BEST})), 0

    run, api = with_api(script, lambda model: race(TINY, Arm("wait_all"), model))
    second = next(b for b in api.bodies if len(b["messages"]) == 3)
    assert second["messages"][1]["content"][0]["name"] == "check_route"
    result = second["messages"][2]["content"][0]
    assert result["tool_use_id"] == "toolu_1" and json.loads(result["content"]) == {"cost": 8, "problem": "none"}
    assert run["result"] == "optimal"


def test_price_uses_the_model_rate():
    assert usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    with pytest.raises(ValueError):
        ClaudeModel("claude-unknown", client=object())
