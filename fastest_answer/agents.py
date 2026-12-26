"""The three agents. Same model, same map, different tools and number of turns."""

from __future__ import annotations

import json

from .grid import MAX_MOVES, Map, cheapest_leg, cost, grade, problem  # noqa: F401  (race.py reads them here)
from .models import ToolCall

ROLES = ("fast", "verified", "explorer")
MAX_TURNS = 6
ANSWER, SUBMIT_NAME = "moves", "submit_route"

TASK = """You plan a route on a weighted grid.
Rows and columns start at 0. The route starts at row 0, column 0 and ends at row {goal}, column {goal}.
It must pass through the checkpoint at row {kr}, column {kc}.
Entering a cell costs its number. A cell marked # is a wall. Cells may be visited more than once.
Write a route as a string of the letters U, D, L and R, for example RRDDL.
Find the cheapest route that follows these rules.

{rows}"""

SYSTEM = {
    "fast": "Answer in one step. Call submit_route with your route.",
    "verified": (
        "Draft a route, then call check_route on it. If the check reports a problem or you see a cheaper route, "
        "revise and check again. Call submit_route once a checked route is your best one."
    ),
    "explorer": (
        "Call cheapest_leg for the leg from the start to the checkpoint and for the leg from the checkpoint to the "
        "end. Join the two move strings in order and call submit_route with the result."
    ),
}


def _tool(name, description, props):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


_MOVES = {"moves": {"type": "string", "description": "Route as letters U, D, L, R"}}
_INT = {"type": "integer"}
SUBMIT = _tool("submit_route", "Submit the final route and finish.", _MOVES)
CHECK = _tool("check_route", "Check a route against the movement rules and the checkpoint. Returns its cost.", _MOVES)
LEG = _tool(
    "cheapest_leg",
    "Return the cheapest moves between two cells.",
    {"from_row": _INT, "from_col": _INT, "to_row": _INT, "to_col": _INT},
)
TOOLS = {"fast": [SUBMIT], "verified": [CHECK, SUBMIT], "explorer": [LEG, SUBMIT]}


def prompt(m: Map) -> str:
    rows = "\n".join(" ".join("#" if v == 0 else str(v) for v in row) for row in m.cells)
    return TASK.format(goal=m.goal[0], kr=m.checkpoint[0], kc=m.checkpoint[1], rows=rows)


def run_tool(m: Map, role: str, call: ToolCall) -> dict:
    """Run one tool. Every result is a small dict of fixed codes, integers and move strings."""
    if call.name not in {t["name"] for t in TOOLS[role]}:
        return {"error": "unknown_tool"}
    if call.name == "cheapest_leg":
        cells = [call.args.get(k) for k in ("from_row", "from_col", "to_row", "to_col")]
        if any(type(v) is not int for v in cells):
            return {"error": "bad_input"}
        leg = cheapest_leg(m, (cells[0], cells[1]), (cells[2], cells[3]))
        return {"cost": leg[0], "moves": leg[1]} if leg else {"error": "unreachable"}
    moves = call.args.get("moves")
    if not isinstance(moves, str) or not moves or len(moves) > MAX_MOVES or set(moves) - set("UDLR"):
        return {"error": "bad_input"}
    if call.name == "submit_route":
        return {"accepted": True}
    found = problem(m, moves)
    return {"problem": found, "cost": cost(m, moves)} if found != "illegal_move" else {"problem": found}


def tool_results(pairs) -> dict:
    """All results of one assistant turn go back in a single user message."""
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": json.dumps(result),
                **({"is_error": True} if "error" in result else {}),
            }
            for call, result in pairs
        ],
    }
