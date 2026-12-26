"""Embed a run file in the replay page. The page makes no network requests."""

from __future__ import annotations

import json
from pathlib import Path

from .grid import all_maps
from .report import complete_blocks, report
from .sqltask import questions

KEEP = ("map", "rep", "arm", "decided", "released", "overrun", "result", "waste", "open_calls", "trace")


def build(runs: list[dict]) -> str:
    runs, grids = complete_blocks(runs), all_maps()
    used = {r["map"] for r in runs}
    data = dict(
        report=report(runs),
        maps={i: dict(level=m.level, cells=m.cells, k=m.checkpoint, best=m.best)
              for i, m in enumerate(grids) if i in used}
        | {i: dict(level=q.level, text=q.text, columns=q.columns)
           for i, q in enumerate(questions(), len(grids)) if i in used},
        runs=[{**{k: r[k] for k in KEEP},
               "rows": [dict(role=x["role"], state=x["state"], result=x["result"], moves=x["moves"], end=x["end"],
                             error=x["error"], waste=x["waste"],
                             steps=[[s["name"], s["a"], s["b"], s["inp"], s["out"]] for s in x["steps"]])
                        for x in r["rows"]]} for r in runs],
    )
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    if page.count("/*DATA*/null") != 1:
        raise ValueError("viewer.html has no data slot")
    return page.replace("/*DATA*/null", text)
