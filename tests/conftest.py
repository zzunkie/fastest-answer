import asyncio

from fastest_answer.clock import run_virtual
from fastest_answer.grid import Map
from fastest_answer.models import ModelFailure, ToolCall, Turn
from fastest_answer.race import Arm, Config, race

# 1  1  1
# 10 #  1      checkpoint: row 2, column 0
# 1  1  1
TINY = Map("easy", ((1, 1, 1), (10, 0, 1), (1, 1, 1)), (2, 0), 8)
SHORT = "RRDD"  # cost 4, misses the checkpoint
DEAR = "DDRR"  # cost 13, legal
BEST = "RRDDLLRR"  # cost 8, legal, passes the goal once on the way


class TimedModel:
    """Each role follows a list of (tool, args, milliseconds, input tokens, output tokens)."""

    name = provider = "scripted"

    def __init__(self, **script):
        self.script = script

    async def turn(self, role, m, system, tools, messages, usage, force_tool=None):
        n = sum(x["role"] == "assistant" for x in messages)
        tool, args, ms, inp, out = self.script[role][n]
        usage.inp = inp
        for i in range(out):
            await asyncio.sleep(ms / 1000 / out)
            usage.out = i + 1
        usage.final = True
        if tool == "fail":
            raise ModelFailure(args)
        if tool == "crash":
            raise RuntimeError(args)
        return Turn([], [ToolCall(f"{role}{n}", tool, args)] if tool else [])


def submit(moves, ms, inp=100, out=10):
    return ("submit_route", {"moves": moves}, ms, inp, out)


def look(moves, ms, inp=100, out=10):
    return ("check_route", {"moves": moves}, ms, inp, out)


def leg(ms, inp=100, out=10):
    return ("cheapest_leg", dict(from_row=0, from_col=0, to_row=2, to_col=0), ms, inp, out)


def standard(**over):
    """fast answers at 100 ms, explorer at 300 ms, verified at 450 ms."""
    script = dict(
        fast=[submit(SHORT, 100)],
        verified=[look(DEAR, 200), submit(DEAR, 250)],
        explorer=[leg(150), submit(BEST, 150)],
    )
    script.update(over)
    return TimedModel(**script)


def play(policy, cancel="drain", model=None, m=TINY, **kw):
    kw.setdefault("cfg", Config())
    return run_virtual(race(m, Arm(policy, cancel), model or standard(), **kw))


def row(run, role):
    return next(r for r in run["rows"] if r["role"] == role)
