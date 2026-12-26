"""Model backends. `ClaudeModel` calls the API; `ScriptedModel` is the offline stand-in.

Both expose one coroutine, `turn()`, which can be cancelled mid-stream. Usage is
written into a `Usage` object owned by the caller, so the tokens seen before a
cancellation are still available afterwards.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

# USD per million tokens (input, output), Anthropic list price for prompts up to 100K tokens.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "scripted": (0.0, 0.0),
}


def usd(model: str, inp: int, out: int) -> float:
    a, b = PRICES[model]
    return (inp * a + out * b) / 1_000_000


@dataclass
class Usage:
    inp: int = 0
    out: int = 0
    final: bool = False  # False: the stream was closed before the last usage report
    first_chunk: float | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Turn:
    content: Any  # passed back to the model unchanged
    calls: list[ToolCall] = field(default_factory=list)
    stop: str = "end_turn"


class ModelFailure(Exception):
    """Carries a fixed error code. Provider messages are never stored."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class ClaudeModel:
    provider = "anthropic"

    def __init__(self, name: str = "claude-haiku-5-5", client: Any = None, max_tokens: int = 4096):
        if name not in PRICES or name == "scripted":
            raise ValueError("unknown model")
        if client is None:
            from anthropic import AsyncAnthropic

            # No hidden retries: a retry would be counted as model latency.
            client = AsyncAnthropic(max_retries=0)
        self.name, self.client, self.max_tokens = name, client, max_tokens

    async def turn(self, role, m, system, tools, messages, usage: Usage, force_tool: str | None = None) -> Turn:
        import anthropic

        request = dict(model=self.name, max_tokens=self.max_tokens, system=system, tools=tools, messages=messages)
        request["output_config"] = {"effort": "low"}
        if force_tool and self.name == "claude-haiku-5-5":  # newer Opus and Sonnet reject forced tools
            request["tool_choice"] = {"type": "tool", "name": force_tool}
        start = asyncio.get_running_loop().time()
        try:
            async with self.client.messages.stream(**request) as stream:
                async for event in stream:
                    if usage.first_chunk is None:
                        usage.first_chunk = asyncio.get_running_loop().time() - start
                    if event.type == "message_start":
                        u = event.message.usage
                        usage.inp = (
                            u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
                        )
                        usage.out = u.output_tokens
                    elif event.type == "message_delta":
                        usage.out = event.usage.output_tokens
                msg = await stream.get_final_message()
        except anthropic.APITimeoutError:
            raise ModelFailure("timeout") from None
        except anthropic.RateLimitError:
            raise ModelFailure("rate_limited") from None
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise ModelFailure("auth") from None
        except anthropic.APIConnectionError:
            raise ModelFailure("connection") from None
        except anthropic.APIStatusError:
            raise ModelFailure("api_status") from None
        except ValueError:  # tool input the SDK could not parse
            raise ModelFailure("bad_output") from None
        usage.final = True
        if msg.stop_reason not in ("tool_use", "end_turn"):
            raise ModelFailure("refusal" if msg.stop_reason == "refusal" else "bad_output")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in msg.content if b.type == "tool_use"]
        return Turn(msg.content, calls, msg.stop_reason)


class ScriptedModel:
    """Deterministic stand-in for tests and rehearsals. Its numbers are not results.

    The fast script writes the cheapest route and forgets the checkpoint. The
    verified script does the same, then repairs after its check fails. The
    explorer script joins two tool results.
    """

    provider = "scripted"
    name = "scripted"

    def __init__(self, ms_per_token: float = 6.0, first_ms: float = 250.0, faults: dict[str, str] | None = None):
        self.ms_per_token, self.first_ms, self.faults = ms_per_token, first_ms, faults or {}

    async def turn(self, role, m, system, tools, messages, usage: Usage, force_tool: str | None = None) -> Turn:
        fault = self.faults.get(role)
        if fault == "hang":
            await asyncio.sleep(3600)
        if fault == "crash":
            raise RuntimeError("private detail that must not leave the process")
        if fault:
            raise ModelFailure(fault)

        n = sum(1 for x in messages if x["role"] == "assistant")
        if m.level == "sql":
            calls, out, size = *_scripted_query(role, m, n), 0
        else:
            calls, out, size = *_scripted_route(role, m, n), len(m.cells) * 4

        usage.inp = (len(system) + sum(len(str(x["content"])) for x in messages)) // 4
        await asyncio.sleep(self.first_ms / 1000)
        usage.first_chunk = self.first_ms / 1000
        for _ in range(out + size):
            await asyncio.sleep(self.ms_per_token / 1000)
            usage.out += 1
        usage.final = True
        made = [ToolCall(f"call_{role}_{n}_{i}", name, args) for i, (name, args) in enumerate(calls)]
        return Turn([{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in made], made, "tool_use")


def _scripted_query(role, q, n):
    """fast counts tracks whatever the question is; the others end with the reference query."""
    right = ("submit_query", {"sql": q.reference})
    if role == "fast":
        return [("submit_query", {"sql": "SELECT COUNT(*) FROM Track"})], 40
    if n:
        return [right], 60
    if role == "verified":
        return [("run_query", {"sql": q.reference})], 90
    return [("column_values", {"table": "Genre", "column": "Name"})], 50


def _scripted_route(role, m, n):
    from .grid import cheapest_leg

    k = m.checkpoint
    direct = cheapest_leg(m, (0, 0), m.goal)[1]
    via = cheapest_leg(m, (0, 0), k)[1] + cheapest_leg(m, k, m.goal)[1]
    if role == "fast":
        calls, out = [("submit_route", {"moves": direct})], 40
    elif role == "verified":
        passes = m.checkpoint in _cells(m, direct)
        script = [("check_route", {"moves": direct})]
        if not passes:
            script.append(("check_route", {"moves": via}))
        script.append(("submit_route", {"moves": direct if passes else via}))
        calls, out = [script[min(n, len(script) - 1)]], (90, 70, 40)[min(n, 2)]
    else:
        legs = [
            ("cheapest_leg", {"from_row": 0, "from_col": 0, "to_row": k[0], "to_col": k[1]}),
            ("cheapest_leg", {"from_row": k[0], "from_col": k[1], "to_row": m.goal[0], "to_col": m.goal[1]}),
        ]
        calls, out = (legs, 80) if n == 0 else ([("submit_route", {"moves": via})], 60)
    return calls, out


def _cells(m, moves):
    from .grid import walk

    return walk(m, moves) or []
