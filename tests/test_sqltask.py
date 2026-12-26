import json

import pytest
from conftest import TimedModel, play, row

from fastest_answer import sqltask
from fastest_answer.models import ToolCall
from fastest_answer.report import check
from fastest_answer.telemetry import safe_json

ALL = sqltask.questions()
USA = ALL[1]
RIGHT, WRONG = "SELECT COUNT(*) FROM Customer WHERE Country = 'USA'", "SELECT COUNT(*) FROM Customer WHERE Country = 'United States'"


def test_every_reference_query_passes_its_own_check():
    assert len(ALL) == 60 == len({q.text for q in ALL})
    assert [q.text for q in ALL if sqltask.grade(q, q.reference) != "correct"] == []
    assert all(safe_json({"sql": q.reference}) == json.dumps({"sql": q.reference}) for q in ALL)


@pytest.mark.parametrize("sql, code", [
    (RIGHT, "none"), (WRONG, "none"), ("", "bad_format"), ("SELECT nothing FROM Customer", "sql_error"),
    ("SELECT City, Country FROM Customer", "wrong_columns"), ("SELECT City FROM Customer WHERE 0", "no_rows"),
    ("DELETE FROM Customer", "sql_error"), ("PRAGMA table_info(Customer)", "sql_error"),
    ("ATTACH 'x.db' AS x", "sql_error"), ("SELECT 1; SELECT 2", "sql_error"),
    ("SELECT COUNT(*) FROM Track a, Track b, Track c", "sql_error"),  # stopped by the time limit
])
def test_gate_codes(sql, code):
    assert sqltask.problem(USA, sql) == code


def test_grade_compares_rows_and_ignores_their_order():
    five = ALL[4]
    assert sqltask.grade(five, five.reference + " ORDER BY LastName DESC") == "correct"
    assert sqltask.grade(five, five.reference + " LIMIT 4") == "wrong"
    assert sqltask.grade(USA, WRONG) == "wrong"
    assert sqltask.grade(USA, "SELECT City, Country FROM Customer") == "invalid"
    assert sqltask.grade(ALL[30], "SELECT CAST(strftime('%Y', InvoiceDate) AS INT), SUM(Total) FROM Invoice GROUP BY 1") == "correct"


def test_tools_answer_and_report_errors():
    def call(role, name, **args):
        return sqltask.run_tool(USA, role, ToolCall("1", name, args))

    assert "USA" in call("explorer", "column_values", table="Customer", column="Country")["values"]
    assert call("explorer", "column_values", table="Customer", column="x")["error"] == "unknown_column"
    assert call("verified", "run_query", sql=RIGHT) == {"rows": 1, "columns": 1, "first": [(13,)]}
    assert call("verified", "run_query", sql="SELECT x")["error"] == "sql_error"
    assert call("fast", "run_query", sql=RIGHT)["error"] == "unknown_tool"
    assert call("fast", "submit_query", sql=3)["error"] == "bad_input"


def test_race_passes_a_plausible_wrong_query_and_retry_replaces_a_broken_one():
    def model(first):
        return TimedModel(fast=[("submit_query", {"sql": first}, 100, 100, 10)],
                          verified=[("submit_query", {"sql": RIGHT}, 500, 100, 10)],
                          explorer=[("submit_query", {"sql": RIGHT}, 300, 100, 10)])

    wrong = play("first_verified", "abort", model(WRONG), USA)
    assert wrong["result"] == "wrong" and row(wrong, "fast")["state"] == "selected"
    broken = play("first_verified", "abort", model("SELECT x"), USA)
    assert broken["result"] == "correct" and row(broken, "explorer")["state"] == "selected"
    assert check(wrong) == check(broken) == []


def test_values_of_the_database_stay_out_of_the_trace():
    out = sqltask.run_tool(USA, "explorer", ToolCall("1", "column_values", {"table": "Customer", "column": "LastName"}))
    assert json.loads(safe_json(out)) == {"rows": 59}
