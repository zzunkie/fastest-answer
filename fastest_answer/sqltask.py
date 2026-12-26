"""The second task: answer a question about a database with one SQL query.

Offers the same names as `agents.py`, so the race code runs either task unchanged.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .agents import _tool
from .models import ToolCall
from .questions import QUESTIONS

ANSWER = "sql"
SUBMIT_NAME = "submit_query"
MAX_SQL, MAX_ROWS, MAX_SECONDS = 2000, 5000, 0.5
DB = Path(__file__).with_name("data") / "chinook.sqlite"

TASK = """Write one SQLite SELECT query that answers a question about a music store database.

{schema}

Question: {text}
Columns to return, in this order: {columns}
Row order does not matter."""

SYSTEM = {
    "fast": "Answer in one step. Call submit_query with your query.",
    "verified": (
        "Draft a query, then call run_query on it and read the rows. If there is an error or the rows do not answer "
        "the question, revise and run it again. Call submit_query once a query you ran is right."
    ),
    "explorer": (
        "Before writing the query, call column_values for the text columns you want to filter on, to see how the values "
        "are stored. If the question needs no such column, look at one that matters to the answer. Then call submit_query."
    ),
}

_SQL = {"sql": {"type": "string", "description": "One SQLite SELECT query"}}
_NAME = {"type": "string"}
SUBMIT = _tool(SUBMIT_NAME, "Submit the final query and finish.", _SQL)
RUN = _tool("run_query", "Run a query. Returns the number of rows and the first five.", _SQL)
VALUES = _tool("column_values", "Return up to 40 distinct values stored in one column.", {"table": _NAME, "column": _NAME})
TOOLS = {"fast": [SUBMIT], "verified": [RUN, SUBMIT], "explorer": [VALUES, SUBMIT]}


@dataclass(frozen=True)
class Question:
    text: str
    columns: str
    reference: str
    level: str = "sql"

    @property
    def width(self) -> int:
        """Number of output columns. Hints such as "rounded to 2 decimals" follow a comma but name no column."""
        return sum(not part.strip().startswith(("rounded", "one row")) for part in self.columns.split(","))


def questions() -> list[Question]:
    return [Question(*q) for q in QUESTIONS]


@lru_cache(1)
def _db() -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    reads = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in reads else sqlite3.SQLITE_DENY)
    return db


@lru_cache(1)
def schema() -> str:
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)  # _db() refuses to read table definitions
    out = []
    for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall():
        columns = db.execute("SELECT name, type FROM pragma_table_info(?)", (table,)).fetchall()
        out.append(f"{table}({', '.join(f'{name} {kind}' for name, kind in columns)})")
    db.close()
    return "\n".join(out)


def execute(sql: str) -> tuple[int, list[tuple]]:
    """Column count and rows. Raises sqlite3.Error for anything that is not one quick read-only query."""
    db, stop = _db(), time.monotonic() + MAX_SECONDS
    db.set_progress_handler(lambda: time.monotonic() > stop, 10_000)
    try:
        cur = db.execute(sql)
        rows = cur.fetchmany(MAX_ROWS)
        return len(cur.description or ()), rows
    finally:
        db.set_progress_handler(None, 0)


def prompt(q: Question) -> str:
    return TASK.format(schema=schema(), text=q.text, columns=q.columns)


def _usable(sql) -> bool:
    return isinstance(sql, str) and 0 < len(sql.strip()) and len(sql) <= MAX_SQL


def run_tool(q: Question, role: str, call: ToolCall) -> dict:
    if call.name not in {t["name"] for t in TOOLS[role]}:
        return {"error": "unknown_tool"}
    if call.name == "column_values":
        table, column = call.args.get("table"), call.args.get("column")
        known = {(t.split("(")[0], c.split()[0]) for t in schema().split("\n") for c in t.split("(", 1)[1].split(", ")}
        if (table, column) not in known:
            return {"error": "unknown_column"}
        rows = execute(f'SELECT DISTINCT "{column}" FROM "{table}" ORDER BY 1')[1]
        return {"rows": len(rows), "values": [v for (v,) in rows[:40]]}
    sql = call.args.get("sql")
    if not _usable(sql):
        return {"error": "bad_input"}
    if call.name == SUBMIT_NAME:
        return {"accepted": True}
    try:
        width, rows = execute(sql)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        return {"error": "sql_error", "message": str(exc)[:200]}
    return {"rows": len(rows), "columns": width, "first": rows[:5]}


def problem(q: Question, sql: str) -> str:
    """What the coordinator can check without knowing the answer."""
    if not _usable(sql):
        return "bad_format"
    try:
        width, rows = execute(sql)
    except (sqlite3.Error, sqlite3.Warning):
        return "sql_error"
    if width != q.width:
        return "wrong_columns"
    return "none" if rows else "no_rows"


def _plain(value):
    try:
        return round(float(value), 2) + 0.0
    except (TypeError, ValueError):
        return value


def grade(q: Question, sql: str) -> str:
    """Compare the rows with those of the reference query, ignoring row order."""
    if problem(q, sql) != "none":
        return "invalid"
    got, want = (sorted([tuple(map(_plain, row)) for row in execute(s)[1]], key=repr) for s in (sql, q.reference))
    return "correct" if got == want else "wrong"


def cost(q: Question, sql: str) -> int:
    """No query that passes the check is known to be better than another."""
    return 0
