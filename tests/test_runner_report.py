import json
from collections import Counter

import pytest
from conftest import play

from fastest_answer.clock import run_virtual
from fastest_answer.models import ModelFailure, ScriptedModel
from fastest_answer.report import arm_stats, check, majority, percentile, report, table
from fastest_answer.runner import ARMS, StopBatch, batch, plan, read_runs


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    path = tmp_path_factory.mktemp("r") / "runs.jsonl"
    run_virtual(batch(ScriptedModel(), path, log=lambda *_: None))
    return read_runs(path)


def quiet(model, path, **kw):
    return run_virtual(batch(model, path, log=lambda *_: None, **kw))


def test_plan_is_paired_and_balanced():
    jobs = list(plan(60, 3))
    assert len(jobs) == 60 * 3 * 4 == len({(i, rep, arm.name) for i, rep, _, arm, _ in jobs})
    first = Counter(order[0] for *_, order in jobs)
    assert set(first.values()) == {240}
    assert Counter(m.level for _, _, m, _, _ in plan(6, 1)) == {"easy": 8, "medium": 8, "hard": 8}


def test_repetitions_can_be_split_over_processes():
    whole = list(plan(6, 3))
    assert whole == [job for rep in range(3) for job in plan(6, 1, rep)]


def test_all_240_scripted_races_are_consistent(runs):
    assert len(runs) == 240
    assert [(r["map"], r["arm"], check(r)) for r in runs if check(r)] == []


def test_check_catches_edited_records(runs):
    base = next(r for r in runs if r["arm"] == "first_arrival.drain")
    for field, value, code in (("waste", base["waste"] + 1, "waste"), ("inp", 1, "tokens"), ("overrun", 9e9, "overrun")):
        assert code in check({**base, field: value})
    two = json.loads(json.dumps(base))
    for r in two["rows"]:
        r["state"] = "selected"
    assert "selected_count" in check(two)


def test_interrupted_batch_resumes_without_repeating(tmp_path):
    path = tmp_path / "a.jsonl"
    assert quiet(ScriptedModel(), path, n_maps=3) == 12
    whole = path.read_text()
    path.write_text(whole[: len(whole) // 2])  # cut in the middle of a line
    kept = len(read_runs(path))
    assert quiet(ScriptedModel(), path, n_maps=3) == 12 - kept
    again = read_runs(path)
    assert len(again) == 12 == len({(r["map"], r["rep"], r["arm"]) for r in again})


def test_damaged_middle_line_is_reported(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\nbroken\n{"a": 2}\n')
    with pytest.raises(ValueError, match="line 2"):
        read_runs(path)


class Paid(ScriptedModel):
    name = "claude-haiku-5-5"


def test_budget_stops_before_the_limit_is_crossed(tmp_path):
    path = tmp_path / "a.jsonl"
    with pytest.raises(StopBatch, match="budget"):
        quiet(Paid(), path, max_usd=0.002)
    spent = sum(r["usd"] for r in read_runs(path))
    assert 0 < spent <= 0.002


def test_batch_stops_when_every_agent_keeps_failing(tmp_path):
    path = tmp_path / "a.jsonl"
    with pytest.raises(StopBatch, match="every agent"):
        quiet(ScriptedModel(faults=dict(fast="auth", verified="auth", explorer="auth")), path)
    assert len(read_runs(path)) == 3


def test_one_model_per_file(tmp_path):
    path = tmp_path / "a.jsonl"
    quiet(ScriptedModel(), path, n_maps=1)
    with pytest.raises(StopBatch, match="another model"):
        quiet(Paid(), path, n_maps=1)


def test_percentile_is_nearest_rank():
    values = [100, 43, 60, 49, 46]
    assert [percentile(values, q) for q in (1, 50, 90)] == [43, 49, 100]
    with pytest.raises(ValueError):
        percentile([], 50)


def test_report_counts_match_the_records(runs):
    rep = report(runs)
    assert (rep["races"], rep["maps"], rep["reps"]) == (240, 60, 1)
    for name, a in rep["arms"].items():
        mine = [r for r in runs if r["arm"] == name]
        assert a["n"] == 60 == a["optimal"] + a["longer"] + a["invalid"] + a["abstain"]
        assert a["waste"] == sum(r["waste"] for r in mine)
        assert sum(rep["levels"][lv][name]["optimal"] for lv in rep["levels"]) == a["optimal"]
    assert rep["arms"]["first_verified.abort"]["overrun_p50"] < rep["arms"]["first_verified.drain"]["overrun_p50"]
    assert table(rep).count("\n") == 5


def test_incomplete_blocks_are_left_out_of_the_comparison(runs):
    assert report(runs[:-1])["races"] == 236
    with pytest.raises(ValueError):
        report(runs[:1])


def test_majority_from_wait_all_equals_a_live_majority_race():
    votes = majority(play("wait_all"))
    live = play("majority")
    assert votes == (live["result"], live["agreed"])


def test_example_is_a_map_where_the_fix_changed_the_answer(runs):
    ex = report(runs)["example"]
    assert ex["races"]["first_arrival.drain"]["result"] != "optimal"
    assert ex["races"]["first_verified.abort"]["result"] == "optimal"


def test_errors_are_counted(tmp_path):
    path = tmp_path / "a.jsonl"
    quiet(ScriptedModel(faults={"explorer": "rate_limited"}), path, n_maps=3)
    assert arm_stats(read_runs(path))["errors"] >= 9
    assert ModelFailure("auth").code == "auth"


def test_arms_cover_the_before_and_after_pair():
    assert [a.name for a in ARMS] == [
        "first_arrival.drain", "first_verified.drain", "first_verified.abort", "wait_all.drain"]


def test_role_stats_count_every_agent_once(runs):
    rep = report(runs)
    waits = [r for r in runs if r["arm"] == "wait_all.drain"]
    assert all(a["n"] == 60 for a in rep["roles"].values())
    assert sum(a["tokens"] for a in rep["roles"].values()) == rep["arms"]["wait_all.drain"]["tokens"]
    assert rep["roles"]["fast"]["invalid"] == sum(
        x["result"] == "invalid" for r in waits for x in r["rows"] if x["role"] == "fast")


def test_solo_batch_is_reported_beside_the_races(tmp_path, runs):
    path = tmp_path / "solo.jsonl"
    assert quiet(ScriptedModel(), path, kind="solo") == 60
    rep = report(runs + read_runs(path))
    assert rep["races"] == 300 and rep["arms"]["solo.drain"]["n"] == 60
    assert rep["example"]["races"]["solo.drain"]["waste"] == 0
    with pytest.raises(ValueError, match="different maps"):
        report(runs + read_runs(path)[:-1])


def test_small_maps_are_reported_apart_from_the_main_table(tmp_path, runs):
    path = tmp_path / "small.jsonl"
    assert quiet(ScriptedModel(), path, kind="small") == 120
    alone, both = report(runs), report(runs + read_runs(path))
    assert both["arms"] == alone["arms"] and both["levels"] == alone["levels"] and both["maps"] == 60
    assert both["races"] == 360 and both["small"]["maps"] == 60
    assert {a["n"] for a in both["small"]["arms"].values()} == {60}
    assert report(runs + read_runs(path)[:-1])["races"] == 358


def test_sql_questions_are_reported_apart_and_need_all_three_settings(tmp_path, runs):
    both, alone = tmp_path / "sql.jsonl", tmp_path / "sqlfast.jsonl"
    assert quiet(ScriptedModel(), both, kind="sql") == 120 and quiet(ScriptedModel(), alone, kind="sqlfast") == 60
    assert report(runs + read_runs(both))["races"] == 240
    rep = report(runs + read_runs(both) + read_runs(alone))
    assert rep["races"] == 420 and rep["arms"] == report(runs)["arms"]
    assert rep["sql"]["arms"]["solo_retry.drain"]["correct"] == 60
    assert rep["sql"]["arms"]["fast_retry.drain"]["wrong"] > 30
    assert all(check(r) == [] for r in read_runs(both) + read_runs(alone))
