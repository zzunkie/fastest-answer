"""Run a batch of races, one JSON line per race, resumable."""

from __future__ import annotations

import json
from pathlib import Path

from .agents import ROLES
from .grid import all_maps
from .race import Arm, Config, race
from .sqltask import questions

# majority is scored from the wait_all races, which already hold all three answers.
ARMS = (
    Arm("first_arrival", "drain"),
    Arm("first_verified", "drain"),
    Arm("first_verified", "abort"),
    Arm("wait_all", "drain"),
)
SOLO, RETRY = (Arm("solo", "drain"),), (Arm("solo_retry", "drain"),)
FAST_RETRY = (Arm("fast_retry", "drain"),)
SMALL_ARMS = (Arm("first_verified", "abort"), Arm("solo_retry", "drain"))
MAIN_IDS = [level * 20 + i for i in range(20) for level in range(3)]
SQL_IDS = list(range(120, 180))
SETS = {"race": (ARMS, MAIN_IDS), "solo": (SOLO, MAIN_IDS), "retry": (RETRY, MAIN_IDS),
        "small": (SMALL_ARMS, list(range(60, 120))), "sql": (SMALL_ARMS, SQL_IDS), "sqlfast": (FAST_RETRY, SQL_IDS)}


class StopBatch(Exception):
    pass


def read_runs(path) -> list[dict]:
    """Finished races. A half-written last line from an interrupted run is ignored."""
    path, out = Path(path), []
    if not path.exists():
        return out
    lines = path.read_text(encoding="utf-8").split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"line {i + 1} is not JSON") from None
    return out


def plan(n_maps: int, reps: int, first_rep: int = 0, kind: str = "race"):
    """Maps spread over the three levels. Agent order and arm order rotate."""
    grids, (arms, ids) = all_maps() + questions(), SETS[kind]
    for rep in range(first_rep, first_rep + reps):
        for i in ids[:n_maps]:
            a, b = (i + rep) % len(ROLES), (i + rep) % len(arms)
            for arm in arms[b:] + arms[:b]:
                yield i, rep, grids[i], arm, ROLES[a:] + ROLES[:a]


async def batch(model, out, *, n_maps=60, reps=1, first_rep=0, kind="race", tracer=None, cfg=None, max_usd=0.0, log=print, race_fn=race):
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    past = read_runs(path)
    if any(r["model"] != model.name for r in past):
        raise StopBatch("this file holds runs of another model")
    if past:  # rewrite, which also removes a half-written last line
        path.write_text("".join(json.dumps(r) + "\n" for r in past), encoding="utf-8")
    done = {(r["map"], r["rep"], r["arm"]) for r in past}
    spent, failed, count = sum(r["usd"] for r in past), 0, 0
    worst = max((r["usd"] for r in past), default=0.0)
    with path.open("a", encoding="utf-8") as fh:
        for i, rep, m, arm, order in plan(n_maps, reps, first_rep, kind):
            if (i, rep, arm.name) in done:
                continue
            if max_usd and spent + worst > max_usd:
                raise StopBatch(f"budget reached at ${spent:.4f}")
            r = await race_fn(m, arm, model, map_id=i, rep=rep, order=order, cfg=cfg or Config(), tracer=tracer)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            count += 1
            spent, worst = spent + r["usd"], max(worst, r["usd"])
            failed = failed + 1 if all(x["state"] == "error" for x in r["rows"]) else 0
            log(f"map {i:02d} rep {rep} {arm.name:<21} {r['result']:<8} {r['decided']:>8.0f} ms "
                f"+{r['overrun']:.0f} ms  ${spent:.4f}")
            if failed == 3:
                raise StopBatch("three races in a row where every agent failed")
    return count
