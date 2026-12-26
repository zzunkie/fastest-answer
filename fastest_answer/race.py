"""Run one race: three agents on one map, one selection policy, one cancel mode."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from . import agents, sqltask
from .agents import MAX_TURNS, ROLES, tool_results
from .grid import Map
from .models import ModelFailure, Usage, usd
from .telemetry import NullTracer

# What the race needs to know about a task: prompts, tools, the rule check and the grading.
KITS = {Map: agents, sqltask.Question: sqltask}
Task = Map | sqltask.Question

POLICIES = ("first_arrival", "first_verified", "wait_all", "majority", "solo", "solo_retry", "fast_retry")
# solo: explorer alone, with the gate. solo_retry: the same, and one fresh attempt when no answer passed the gate.
# fast_retry: solo_retry with fast instead of explorer.
GATED = ("first_verified", "solo", "solo_retry", "fast_retry")
ALONE = {"solo": "explorer", "solo_retry": "explorer", "fast_retry": "fast"}
CANCEL = ("drain", "abort")
# drain: a losing agent notices the decision only between steps, so a running
#        model call finishes first.
# abort: the decision closes the losing agents' open model streams.

ERRORS = (
    "timeout", "rate_limited", "auth", "connection", "api_status",
    "refusal", "bad_output", "no_answer", "internal",
)


@dataclass(frozen=True)
class Arm:
    policy: str
    cancel: str = "drain"

    def __post_init__(self):
        if self.policy not in POLICIES or self.cancel not in CANCEL:
            raise ValueError("unknown arm")

    @property
    def name(self) -> str:
        return f"{self.policy}.{self.cancel}"


@dataclass
class Config:
    agent_timeout: float = 60.0
    tool_delay: float = 0.0  # simulated tool time, used only with the scripted model


@dataclass
class Row:
    role: str
    moves: str = ""  # the answer: a route, or a query in the SQL task
    end: float = 0.0
    state: str = "running"  # selected, rejected, late, cancelled, error
    error: str = ""
    result: str = "unknown"
    steps: list[dict] = field(default_factory=list)


class _Stopped(Exception):
    pass


async def _agent(row: Row, m: Task, model, cfg: Config, stop: asyncio.Event, clock, trace):
    kit = KITS[type(m)]
    span = trace.agent(row.role, clock())
    messages = [{"role": "user", "content": kit.prompt(m)}]
    aborted = False
    try:
        async with asyncio.timeout(cfg.agent_timeout):
            for _ in range(MAX_TURNS):
                if stop.is_set():
                    raise _Stopped
                turn = await _model_step(row, m, model, messages, clock, trace, span)
                pairs = []
                for call in turn.calls:
                    if stop.is_set():
                        raise _Stopped
                    result = await _tool_step(row, m, call, cfg, clock, trace, span)
                    pairs.append((call, result))
                    if result.get("accepted"):
                        row.moves = call.args[kit.ANSWER]
                        return
                if not pairs:
                    raise ModelFailure("no_answer")
                messages += [{"role": "assistant", "content": turn.content}, tool_results(pairs)]
            raise ModelFailure("no_answer")
    except _Stopped:
        row.state = "cancelled"
    except asyncio.CancelledError:
        row.state, aborted = "cancelled", True
        if not stop.is_set():  # cancelled from outside the race
            raise
    except TimeoutError:
        row.state, row.error = "error", "timeout"
    except ModelFailure as exc:
        row.state, row.error = "error", exc.code if exc.code in ERRORS else "internal"
    except Exception:
        row.state, row.error = "error", "internal"
    finally:
        row.end = clock()
        trace.end_agent(span, row, aborted)


async def _model_step(row, m, model, messages, clock, trace, parent):
    kit, usage, a = KITS[type(m)], Usage(), clock()
    step = dict(kind="chat", name="chat", a=a, b=a, inp=0, out=0, final=False, status="ok")
    row.steps.append(step)
    span = trace.chat(parent, model, a)
    force = kit.SUBMIT_NAME if row.role == "fast" else None
    try:
        return await model.turn(row.role, m, kit.SYSTEM[row.role], kit.TOOLS[row.role], messages, usage, force)
    except asyncio.CancelledError:
        step["status"] = "cancelled"
        raise
    except Exception:
        step["status"] = "error"
        raise
    finally:
        step.update(b=clock(), inp=usage.inp, out=usage.out, final=usage.final)
        trace.end_chat(span, model, usage, step)


async def _tool_step(row, m, call, cfg, clock, trace, parent):
    a = clock()
    span = trace.tool(parent, call.name, a)
    if cfg.tool_delay:
        await asyncio.sleep(cfg.tool_delay)
    result = KITS[type(m)].run_tool(m, row.role, call)
    b = clock()
    row.steps.append(dict(kind="tool", name=call.name, a=a, b=b, inp=0, out=0, final=True,
                          status="error" if "error" in result else "ok"))
    trace.end_tool(span, call.args, result, b)
    return result


async def race(m: Task, arm: Arm, model, *, map_id=0, rep=0, order=ROLES, cfg=None, tracer=None) -> dict:
    cfg, tracer = cfg or Config(), tracer or NullTracer()
    if arm.policy in ALONE:
        order = (ALONE[arm.policy],)
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    def clock() -> float:
        return round((loop.time() - t0) * 1000, 3)

    trace = tracer.race(map_id=map_id, rep=rep, level=m.level, arm=arm)
    stop, inbox = asyncio.Event(), asyncio.Queue()
    rows, tasks = [], []

    async def entrant(row: Row):
        try:
            await _agent(row, m, model, cfg, stop, clock, trace)
        finally:
            inbox.put_nowait(row)

    def enter(role: str):
        rows.append(Row(role))
        tasks.append(asyncio.create_task(entrant(rows[-1])))

    for role in order:
        enter(role)
    arrived: list[Row] = []
    winner = None
    decision_span = trace.decision(0.0)
    try:
        heard = 0
        while heard < len(rows):
            row = await inbox.get()
            heard += 1
            if row.state != "error":
                arrived.append(row)
                if arm.policy == "first_arrival":
                    winner = row
                elif arm.policy in GATED and await _gate(row, m, cfg, clock, trace, decision_span):
                    winner = row
            if winner:
                break
            if arm.policy in ("solo_retry", "fast_retry") and len(rows) == 1:
                enter(order[0])
        agreed = 0
        if winner is None:
            winner, agreed = _choose(arm.policy, m, arrived)
        decided = clock()
        stop.set()
        trace.end_decision(decision_span, decided, winner.role if winner else "none")
        if arm.cancel == "abort":
            for task in tasks:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for task in tasks:
            task.cancel()

    # Grading happens here, after the coordinator has finished.
    for row in rows:
        if row is winner:
            row.state = "selected"
        elif row in arrived:
            row.state = "rejected"
        elif row.state == "running":  # finished its answer after the decision
            row.state = "late"
        if row.moves:
            row.result = KITS[type(m)].grade(m, row.moves)

    released = max([decided] + [r.end for r in rows])
    out = summarize(rows, decided)
    record = dict(
        map=map_id, rep=rep, level=m.level, arm=arm.name, policy=arm.policy, cancel=arm.cancel,
        model=model.name, order=list(order),
        rows=[dict(role=r.role, state=r.state, error=r.error, result=r.result, moves=r.moves, end=r.end,
                   waste=_tokens(r) if r.state in WASTED else 0, steps=r.steps) for r in rows],
        decided=decided, released=released, overrun=round(released - decided, 3),
        result=winner.result if winner else "abstain", agreed=agreed, attempts=len(rows) - len(order) + 1,
        usd=usd(model.name, out["inp"], out["out"]), **out,
    )
    record["trace"] = trace.finish(record)
    return record


WASTED = ("cancelled", "late", "error")


def _tokens(row: Row) -> int:
    return sum(s["inp"] + s["out"] for s in row.steps)


def summarize(rows, decided: float) -> dict:
    rows = list(rows)
    chats = [s for r in rows for s in r.steps if s["kind"] == "chat"]
    lost = [s for r in rows if r.state in WASTED for s in r.steps if s["kind"] == "chat"]
    return dict(
        inp=sum(s["inp"] for s in chats),
        out=sum(s["out"] for s in chats),
        waste=sum(_tokens(r) for r in rows if r.state in WASTED),
        # Tokens of losing calls that were still running at the decision.
        waste_open=sum(s["inp"] + s["out"] for s in lost if s["b"] > decided),
        open_calls=sum(1 for s in lost if s["b"] > decided),
        partial_calls=sum(1 for s in chats if not s["final"]),
    )


async def _gate(row, m, cfg, clock, trace, parent) -> bool:
    """The coordinator's own rule check on an arriving route."""
    kit, a = KITS[type(m)], clock()
    span = trace.tool(parent, "gate", a)
    if cfg.tool_delay:
        await asyncio.sleep(cfg.tool_delay)
    found = kit.problem(m, row.moves)
    b = clock()
    row.steps.append(dict(kind="tool", name="gate", a=a, b=b, inp=0, out=0, final=True, status="ok"))
    trace.end_tool(span, {kit.ANSWER: row.moves}, {"problem": found}, b)
    return found == "none"


def _choose(policy: str, m: Task, arrived: list[Row]):
    kit = KITS[type(m)]
    if policy == "wait_all":
        legal = [r for r in arrived if kit.problem(m, r.moves) == "none"]
        return min(legal, key=lambda r: kit.cost(m, r.moves), default=None), 0
    if policy == "majority":
        votes = Counter(r.moves for r in arrived)
        best = max(arrived, key=lambda r: votes[r.moves], default=None)
        return best, votes[best.moves] if best else 0
    return None, 0
