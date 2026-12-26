"""Turn a run file into the numbers used by the post, the video and the viewer."""

from __future__ import annotations

from collections import Counter

from .agents import ROLES
from .race import ALONE, WASTED

SOLO, RETRY = "solo.drain", "solo_retry.drain"  # optional: explorer alone, run as separate batches
ORDER = ("first_arrival.drain", "first_verified.drain", "first_verified.abort", "wait_all.drain")
# Settings of the two side experiments, reported apart from the main table.
SIDE = {"small": ("first_verified.abort", RETRY), "sql": ("first_verified.abort", RETRY, "fast_retry.drain")}
RESULTS = ("optimal", "longer", "correct", "wrong", "invalid", "abstain")


def percentile(values, q: int):
    """Nearest rank."""
    xs = sorted(values)
    if not xs:
        raise ValueError("empty")
    return xs[max((q * len(xs) + 99) // 100, 1) - 1]


def majority(run: dict) -> tuple[str, int]:
    """Score a majority vote on a wait_all race. Ties go to the earliest answer."""
    rows = sorted((r for r in run["rows"] if r["moves"] and r["state"] in ("selected", "rejected")),
                  key=lambda r: r["end"])
    votes = Counter(r["moves"] for r in rows)
    best = max(rows, key=lambda r: votes[r["moves"]], default=None)
    return (best["result"], votes[best["moves"]]) if best else ("abstain", 0)


def arm_stats(runs: list[dict]) -> dict:
    res = Counter(r["result"] for r in runs)
    return dict(
        n=len(runs),
        **{k: res[k] for k in RESULTS},
        decided_p50=percentile([r["decided"] for r in runs], 50),
        decided_p90=percentile([r["decided"] for r in runs], 90),
        released_p50=percentile([r["released"] for r in runs], 50),
        overrun_p50=percentile([r["overrun"] for r in runs], 50),
        overrun_p90=percentile([r["overrun"] for r in runs], 90),
        overrun_max=max(r["overrun"] for r in runs),
        tokens=sum(r["inp"] + r["out"] for r in runs),
        waste=sum(r["waste"] for r in runs),
        waste_open=sum(r["waste_open"] for r in runs),
        open_calls=sum(r["open_calls"] for r in runs),
        errors=sum(x["state"] == "error" for r in runs for x in r["rows"]),
        usd=round(sum(r["usd"] for r in runs), 6),
        retries=sum(r.get("attempts", 1) > 1 for r in runs),
        winners=dict(Counter(x["role"] for r in runs for x in r["rows"] if x["state"] == "selected")),
    )


def role_stats(waits: list[dict]) -> dict:
    """Each agent on its own, from the wait_all races, where every agent finishes."""
    out = {}
    for role in ROLES:
        rows = [x for r in waits for x in r["rows"] if x["role"] == role]
        res = Counter(x["result"] for x in rows)
        out[role] = dict(
            n=len(rows), **{k: res[k] for k in ("optimal", "longer", "invalid", "unknown")},
            end_p50=percentile([x["end"] for x in rows], 50), end_p90=percentile([x["end"] for x in rows], 90),
            out_p50=percentile([sum(s["out"] for s in x["steps"]) for x in rows], 50),
            tokens=sum(s["inp"] + s["out"] for x in rows for s in x["steps"]),
        )
    return out


def complete_blocks(runs: list[dict]) -> list[dict]:
    """Keep only (map, rep) blocks that have every arm, so the arms stay paired."""
    def need(r):
        return SIDE.get(r["level"], ORDER)

    seen = Counter((r["map"], r["rep"]) for r in runs if r["arm"] in need(r))
    return [r for r in runs if seen[r["map"], r["rep"]] == len(need(r))]


def report(runs: list[dict]) -> dict:
    everything = complete_blocks(runs)
    side = {lv: [r for r in everything if r["level"] == lv] for lv in SIDE}
    runs = [r for r in everything if r["level"] not in SIDE]
    arms = [a for a in (*ORDER, SOLO, RETRY) if any(r["arm"] == a for r in runs)]
    if len({sum(r["arm"] == a for r in runs) for a in arms}) > 1:
        raise ValueError("the arms cover different maps")
    if not runs:
        raise ValueError("no complete block")
    models = {r["model"] for r in everything}
    if len(models) != 1:
        raise ValueError("mixed models")
    waits = [r for r in runs if r["arm"] == "wait_all.drain"]
    votes = [majority(r) for r in waits]
    return dict(
        model=models.pop(),
        maps=len({r["map"] for r in runs}),
        reps=len({r["rep"] for r in runs}),
        races=len(everything),
        usd=round(sum(r["usd"] for r in everything), 4),
        arms={a: arm_stats([r for r in runs if r["arm"] == a]) for a in arms},
        levels={lv: {a: arm_stats([r for r in runs if r["arm"] == a and r["level"] == lv]) for a in arms}
                for lv in sorted({r["level"] for r in runs})},
        **{lv: dict(maps=len({r["map"] for r in rows}),
                    arms={a: arm_stats([r for r in rows if r["arm"] == a]) for a in SIDE[lv] if rows})
           for lv, rows in side.items()},
        roles=role_stats(waits),
        majority=dict(optimal=sum(v[0] == "optimal" for v in votes), no_agreement=sum(v[1] < 2 for v in votes)),
        example=example(runs),
    )


def example(runs: list[dict]) -> dict:
    """The race for the walkthrough: the median baseline overrun among races where
    the first answer was wrong and the gated race was right, or among all races
    when none fits."""
    by = {}
    for r in runs:
        by.setdefault((r["map"], r["rep"]), {})[r["arm"]] = r
    fits = [b for b in by.values()
            if b[ORDER[0]]["result"] != "optimal" and b[ORDER[2]]["result"] == "optimal"]
    ranked = sorted(fits or by.values(), key=lambda b: b[ORDER[0]]["overrun"])
    best = ranked[(len(ranked) - 1) // 2]
    return dict(fits=len(fits), map=best[ORDER[0]]["map"], rep=best[ORDER[0]]["rep"],
                races={a: {k: best[a][k] for k in ("result", "decided", "released", "overrun", "waste", "waste_open",
                                                   "open_calls", "trace")} for a in (*ORDER, SOLO, RETRY) if a in best})


def table(rep: dict) -> str:
    head = ("| Policy | Losing agents | Best answer | Passed the check, not the best | Failed the check | Decision p50 | Decision p90 "
            "| Time after decision p50 | Wasted tokens |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
    label = {"drain": "finish the open call", "abort": "stream closed"}
    lines = [head]
    side = [(f"{label}: {k}", a) for lv, label in (("small", "small maps"), ("sql", "SQL")) for k, a in rep[lv]["arms"].items()]
    for name, a in [*rep["arms"].items(), *side]:
        policy, cancel = name.rsplit(": ", 1)[-1].split(".")
        lost = "none" if policy in ("wait_all", *ALONE) else label[cancel]
        lines.append(
            f"| {name.split('.')[0].replace('_', ' ')} | {lost} | {a['optimal'] + a['correct']}/{a['n']} | {a['longer'] + a['wrong']} | {a['invalid']} "
            f"| {a['decided_p50'] / 1000:.2f} s | {a['decided_p90'] / 1000:.2f} s "
            f"| {a['overrun_p50'] / 1000:.2f} s | {a['waste']:,} |")
    return "\n".join(lines)


def check(run: dict) -> list[str]:
    """Consistency rules every record must satisfy."""
    bad, rows = [], run["rows"]
    chosen = [r for r in rows if r["state"] == "selected"]
    if len(chosen) != (0 if run["result"] == "abstain" else 1):
        bad.append("selected_count")
    if chosen and chosen[0]["result"] != run["result"]:
        bad.append("result")
    if run["released"] < run["decided"] or abs(run["overrun"] - (run["released"] - run["decided"])) > 0.01:
        bad.append("overrun")
    total = waste = 0
    for r in rows:
        used = sum(s["inp"] + s["out"] for s in r["steps"])
        total, waste = total + used, waste + (used if r["state"] in WASTED else 0)
        if r["waste"] != (used if r["state"] in WASTED else 0):
            bad.append("waste:" + r["role"])
        if r["state"] in ("cancelled", "error") and r["moves"]:
            bad.append("moves:" + r["role"])
        if any(s["a"] > s["b"] for s in r["steps"]):
            bad.append("step:" + r["role"])
        if r["state"] in WASTED and any(s["a"] > run["decided"] for s in r["steps"]):
            bad.append("started_after_decision:" + r["role"])
    if total != run["inp"] + run["out"]:
        bad.append("tokens")
    if waste != run["waste"]:
        bad.append("waste")
    return bad
