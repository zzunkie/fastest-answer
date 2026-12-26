import asyncio

import pytest
from conftest import BEST, DEAR, SHORT, TINY, look, play, row, standard, submit

from fastest_answer.clock import run_virtual
from fastest_answer.models import ModelFailure, ScriptedModel
from fastest_answer.race import CANCEL, POLICIES, Arm, Config, race
from fastest_answer.report import check


def states(run):
    return {r["role"]: r["state"] for r in run["rows"]}


# Hand trace of `standard()`: fast 100 ms (invalid), explorer 300 ms (optimal), verified 450 ms (longer).
@pytest.mark.parametrize(
    "policy, cancel, decided, released, result, waste",
    [
        ("first_arrival", "drain", 100, 200, "invalid", 220),  # both losers finish one 110-token call
        ("first_arrival", "abort", 100, 100, "invalid", 211),  # 100 input each, about 5 and 6 output tokens seen
        ("first_verified", "drain", 300, 450, "optimal", 220),
        ("first_verified", "abort", 300, 300, "optimal", 214),  # one full call, then 100 input and 4 output tokens
        ("wait_all", "drain", 450, 450, "optimal", 0),
        ("majority", "drain", 450, 450, "invalid", 0),
    ],
)
def test_policy_outcomes_match_the_hand_trace(policy, cancel, decided, released, result, waste):
    run = play(policy, cancel)
    assert run["decided"] == pytest.approx(decided, abs=0.01)
    assert run["released"] == pytest.approx(released, abs=0.01)
    assert run["result"] == result
    assert run["waste"] == pytest.approx(waste, abs=2 if cancel == "abort" else 0)
    assert check(run) == []


def test_first_arrival_takes_the_unchecked_route():
    run = play("first_arrival")
    assert states(run) == {"fast": "selected", "verified": "cancelled", "explorer": "cancelled"}
    assert row(run, "fast")["moves"] == SHORT
    assert [s["name"] for s in row(run, "fast")["steps"]] == ["chat", "submit_route"]


def test_gate_rejects_first_answer_and_accepts_the_next():
    run = play("first_verified")
    assert states(run)["fast"] == "rejected" and states(run)["explorer"] == "selected"
    assert row(run, "fast")["steps"][-1]["name"] == "gate"
    assert row(run, "explorer")["steps"][-1]["name"] == "gate"


def test_drain_lets_the_open_call_finish_but_starts_no_new_step():
    run = play("first_arrival", "drain")
    for role in ("verified", "explorer"):
        steps = row(run, role)["steps"]
        assert [s["name"] for s in steps] == ["chat"]
        assert steps[0]["final"] and steps[0]["b"] > run["decided"]
    assert run["open_calls"] == 2 and run["waste_open"] == run["waste"]


def test_abort_closes_open_calls_and_keeps_the_tokens_seen_so_far():
    run = play("first_arrival", "abort")
    assert run["overrun"] == 0
    for role in ("verified", "explorer"):
        s = row(run, role)["steps"][0]
        assert s["status"] == "cancelled" and not s["final"]
        assert s["inp"] == 100 and 0 < s["out"] < 10
    assert run["partial_calls"] == 2


def test_wait_all_picks_the_cheapest_legal_route():
    assert states(play("wait_all")) == {"fast": "rejected", "verified": "rejected", "explorer": "selected"}


def test_majority_needs_equal_routes_and_ties_go_to_the_earliest():
    split = play("majority")
    assert split["agreed"] == 1 and states(split)["fast"] == "selected"
    agree = play("majority", model=standard(explorer=[submit(DEAR, 300)]))
    assert agree["agreed"] == 2 and agree["result"] == "longer" and states(agree)["explorer"] == "selected"


def test_gate_time_is_part_of_the_decision_time():
    free = play("first_verified")
    paid = play("first_verified", cfg=Config(tool_delay=0.003))
    # The explorer runs two tools (6 ms), then the gate checks its route (3 ms).
    assert free["decided"] == pytest.approx(300, abs=0.01)
    assert paid["decided"] == pytest.approx(309, abs=0.01)


def test_all_routes_failing_the_gate_ends_in_abstain():
    bad = standard(verified=[submit(SHORT, 200)], explorer=[submit(SHORT, 300)])
    run = play("first_verified", model=bad)
    assert run["result"] == "abstain" and set(states(run).values()) == {"rejected"}
    assert check(run) == []


def test_simultaneous_answer_is_kept_graded_and_counted_as_unused():
    run = play("first_arrival", model=standard(explorer=[submit(BEST, 100)]))
    late = next(r for r in run["rows"] if r["state"] == "late")
    assert {late["role"], next(r["role"] for r in run["rows"] if r["state"] == "selected")} == {"fast", "explorer"}
    assert late["result"] in ("optimal", "invalid") and late["waste"] == 110
    assert check(run) == []


@pytest.mark.parametrize("code", ["rate_limited", "auth", "refusal", "connection"])
def test_one_failing_agent_does_not_stop_the_race(code):
    run = play("first_verified", model=standard(explorer=[("fail", code, 50, 100, 10)]))
    assert (row(run, "explorer")["state"], row(run, "explorer")["error"]) == ("error", code)
    assert run["result"] == "longer" and row(run, "explorer")["waste"] == 110
    assert check(run) == []


def test_unexpected_exception_is_stored_as_a_code_without_its_message():
    run = play("first_verified", model=standard(explorer=[("crash", "secret detail", 50, 100, 10)]))
    assert row(run, "explorer")["error"] == "internal"
    assert "secret" not in str(run)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("cancel", CANCEL)
def test_every_policy_survives_three_failing_agents(policy, cancel):
    dead = {r: [("fail", "api_status", 10 + i, 5, 1)] for i, r in enumerate(("fast", "verified", "explorer"))}
    run = play(policy, cancel, model=standard(**dead))
    assert run["result"] == "abstain" and set(states(run).values()) == {"error"}
    assert check(run) == []


def test_hanging_agent_times_out_and_wait_all_still_answers():
    slow = ScriptedModel(faults={"explorer": "hang"})
    run = play("wait_all", model=slow, cfg=Config(agent_timeout=20))
    assert row(run, "explorer")["error"] == "timeout"
    assert run["result"] == "optimal" and run["decided"] == pytest.approx(20_000, abs=1)


def test_agent_without_tool_call_or_with_endless_checks_ends_as_no_answer():
    silent = play("wait_all", model=standard(fast=[(None, {}, 10, 5, 1)]))
    looping = play("wait_all", model=standard(verified=[look(DEAR, 10)] * 10))
    assert row(silent, "fast")["error"] == "no_answer"
    assert row(looping, "verified")["error"] == "no_answer"
    assert sum(s["kind"] == "chat" for s in row(looping, "verified")["steps"]) == 6


def test_malformed_submit_goes_back_to_the_model_as_a_tool_error():
    run = play("wait_all", model=standard(fast=[submit("right right", 50), submit(BEST, 50)]))
    steps = row(run, "fast")["steps"]
    assert [s["status"] for s in steps] == ["ok", "error", "ok", "ok"]
    assert row(run, "fast")["result"] == "optimal"


def test_agents_differ_in_measured_work():
    run = play("wait_all", model=ScriptedModel())
    calls = {r["role"]: sum(s["kind"] == "chat" for s in r["steps"]) for r in run["rows"]}
    assert calls["fast"] == 1 and calls["verified"] >= 2 and calls["explorer"] >= 2


def test_outer_cancellation_stops_every_agent():
    async def main():
        task = asyncio.create_task(race(TINY, Arm("wait_all"), standard()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.001)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    assert run_virtual(main()) == []


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError):
        Arm("fastest")


def test_solo_runs_only_the_explorer_behind_the_gate():
    run = play("solo")
    assert states(run) == {"explorer": "selected"}
    assert run["waste"] == 0 and run["result"] == "optimal"
    assert [s["name"] for s in run["rows"][0]["steps"]][-1] == "gate"


def test_solo_retry_starts_over_once_after_a_rejected_route():
    bad = standard(explorer=[submit(SHORT, 300)])
    run = play("solo_retry", model=bad)
    assert [r["state"] for r in run["rows"]] == ["rejected", "rejected"]
    assert (run["result"], run["attempts"]) == ("abstain", 2)
    assert run["rows"][1]["steps"][0]["a"] >= run["rows"][0]["end"]
    assert run["decided"] == pytest.approx(600, abs=0.01) and check(run) == []


def test_fast_retry_runs_only_fast():
    run = play("fast_retry")
    assert [r["role"] for r in run["rows"]] == ["fast", "fast"] and run["result"] == "abstain" and check(run) == []


def test_solo_retry_does_not_repeat_a_good_answer_and_recovers_from_an_error():
    good = play("solo_retry")
    assert (len(good["rows"]), good["attempts"], good["result"]) == (1, 1, "optimal")

    class Flaky(type(standard())):
        async def turn(self, *a, **k):
            if not self.failed:
                self.failed = True
                raise ModelFailure("connection")
            return await super().turn(*a, **k)

    model = Flaky(**standard().script)
    model.failed = False
    run = play("solo_retry", model=model)
    assert [r["state"] for r in run["rows"]] == ["error", "selected"]
    assert run["result"] == "optimal" and check(run) == []
