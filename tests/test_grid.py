import pytest
from conftest import BEST, DEAR, SHORT, TINY

from fastest_answer.agents import run_tool
from fastest_answer.grid import MAX_MOVES, all_maps, cheapest_leg, cost, grade, maps, problem, walk
from fastest_answer.models import ToolCall


def relaxed_optimum(m):
    """Independent optimum over (cell, checkpoint seen) by repeated relaxation. No Dijkstra."""
    n, best = len(m.cells), {((0, 0), False): 0}
    changed = True
    while changed:
        changed = False
        for (cell, seen), c in list(best.items()):
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                r, k = cell[0] + dr, cell[1] + dc
                if 0 <= r < n and 0 <= k < n and m.cells[r][k]:
                    key, total = ((r, k), seen or (r, k) == m.checkpoint), c + m.cells[r][k]
                    if total < best.get(key, 10**9):
                        best[key], changed = total, True
    return best.get(((n - 1, n - 1), True))


def test_sixty_distinct_maps_match_an_independent_optimum():
    ms = maps()
    assert [m.level for m in ms] == ["easy"] * 20 + ["medium"] * 20 + ["hard"] * 20
    assert len({(m.cells, m.checkpoint) for m in ms}) == 60
    for m in ms:
        assert m.open(m.checkpoint)
        assert m.best == relaxed_optimum(m)


def test_maps_are_reproducible_from_the_seed():
    assert maps() == maps()
    assert maps(seed=1) != maps()


def test_tiny_costs_and_grades():
    assert [cost(TINY, x) for x in (SHORT, DEAR, BEST)] == [4, 13, 8]
    assert [grade(TINY, x) for x in (SHORT, DEAR, BEST)] == ["invalid", "longer", "optimal"]
    assert relaxed_optimum(TINY) == TINY.best


@pytest.mark.parametrize(
    "moves, code",
    [
        (SHORT, "missed_checkpoint"),
        ("RD", "illegal_move"),  # wall
        ("L", "illegal_move"),  # off the map
        ("DD", "missed_goal"),
        (BEST, "none"),
        ("", "bad_format"),
        ("RRXD", "bad_format"),
        ("rrdd", "bad_format"),
        ("R" * (MAX_MOVES + 1), "bad_format"),
        (None, "bad_format"),
    ],
)
def test_rule_check_reports_one_code(moves, code):
    assert problem(TINY, moves) == code
    assert (grade(TINY, moves) == "invalid") == (code != "none")


def test_cheapest_leg_returns_walkable_moves_with_matching_cost():
    for m in maps()[::7]:
        c, moves = cheapest_leg(m, (0, 0), m.checkpoint)
        assert walk(m, moves)[-1] == m.checkpoint and cost(m, moves) == c


@pytest.mark.parametrize("a, b", [((0, 0), (1, 1)), ((9, 9), (0, 0)), ((-1, 0), (0, 0))])
def test_cheapest_leg_refuses_walls_and_cells_off_the_map(a, b):
    assert cheapest_leg(TINY, a, b) is None


@pytest.mark.parametrize(
    "role, name, args, expected",
    [
        ("fast", "check_route", {"moves": BEST}, {"error": "unknown_tool"}),
        ("verified", "check_route", {"moves": BEST}, {"problem": "none", "cost": 8}),
        ("verified", "check_route", {"moves": "RD"}, {"problem": "illegal_move"}),
        ("verified", "check_route", {"moves": "go right"}, {"error": "bad_input"}),
        ("verified", "submit_route", {}, {"error": "bad_input"}),
        ("explorer", "cheapest_leg", dict(from_row=0, from_col=0, to_row=2, to_col=0), {"cost": 6, "moves": "RRDDLL"}),
        ("explorer", "cheapest_leg", dict(from_row=0, from_col=0, to_row=1, to_col=1), {"error": "unreachable"}),
        ("explorer", "cheapest_leg", dict(from_row="0", from_col=0, to_row=1, to_col=1), {"error": "bad_input"}),
        ("explorer", "cheapest_leg", dict(from_row=True, from_col=0, to_row=1, to_col=1), {"error": "bad_input"}),
    ],
)
def test_tools_validate_model_input(role, name, args, expected):
    assert run_tool(TINY, role, ToolCall("x", name, args)) == expected


def test_small_maps_follow_the_main_ones():
    ms = all_maps()
    assert ms[:60] == maps() and [m.level for m in ms[60:]] == ["small"] * 60
    assert len({(m.cells, m.checkpoint) for m in ms}) == 120
    assert all(m.best == relaxed_optimum(m) for m in ms[60:])
