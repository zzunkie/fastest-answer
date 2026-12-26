"""Weighted grid maps, route rules and the exact grader.

A route is a string of moves (U, D, L, R) from the top-left cell to the
bottom-right cell. It must pass through the checkpoint. Entering a cell costs
its number; walls are 0 and cannot be entered. Cells may be revisited.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from random import Random

STEP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
MAX_MOVES = 200
LEVELS = (("easy", 5, 0.08, 2), ("medium", 7, 0.18, 5), ("hard", 9, 0.28, 9))
SMALL = (("small", 3, 0.08, 2),)  # small enough for a single model call to get some of them right

Cell = tuple[int, int]


@dataclass(frozen=True)
class Map:
    level: str
    cells: tuple[tuple[int, ...], ...]
    checkpoint: Cell
    best: int

    @property
    def goal(self) -> Cell:
        return len(self.cells) - 1, len(self.cells) - 1

    def open(self, cell: Cell) -> bool:
        n = len(self.cells)
        return 0 <= cell[0] < n and 0 <= cell[1] < n and self.cells[cell[0]][cell[1]] > 0


def walk(m: Map, moves: str, start: Cell = (0, 0)) -> list[Cell] | None:
    """Cells visited by `moves`, or None when a move leaves the map or hits a wall."""
    cell, seen = start, [start]
    for ch in moves:
        dr, dc = STEP[ch]
        cell = cell[0] + dr, cell[1] + dc
        if not m.open(cell):
            return None
        seen.append(cell)
    return seen


def problem(m: Map, moves: str) -> str:
    """Rule check used by the check tool and the gate. It never sees the optimum."""
    if not isinstance(moves, str) or not moves or len(moves) > MAX_MOVES or set(moves) - set(STEP):
        return "bad_format"
    seen = walk(m, moves)
    if seen is None:
        return "illegal_move"
    if m.checkpoint not in seen:
        return "missed_checkpoint"
    if seen[-1] != m.goal:
        return "missed_goal"
    return "none"


def cost(m: Map, moves: str, start: Cell = (0, 0)) -> int:
    seen = walk(m, moves, start)
    if seen is None:
        raise ValueError("illegal route")
    return sum(m.cells[r][c] for r, c in seen[1:])


def grade(m: Map, moves: str) -> str:
    """Independent grading after the coordinator has decided."""
    if problem(m, moves) != "none":
        return "invalid"
    return "optimal" if cost(m, moves) == m.best else "longer"


def cheapest_leg(m: Map, a: Cell, b: Cell) -> tuple[int, str] | None:
    """Dijkstra between two cells."""
    if not (m.open(a) and m.open(b)):
        return None
    queue, done = [(0, "", a)], set()
    while queue:
        c, moves, cell = heappop(queue)
        if cell == b:
            return c, moves
        if cell in done:
            continue
        done.add(cell)
        for ch, (dr, dc) in STEP.items():
            nxt = cell[0] + dr, cell[1] + dc
            if m.open(nxt) and nxt not in done:
                heappush(queue, (c + m.cells[nxt[0]][nxt[1]], moves + ch, nxt))
    return None


def maps(per_level: int = 20, seed: int = 1213, levels=LEVELS) -> list[Map]:
    rng, out, seen = Random(seed), [], set()
    for level, n, wall, top in levels:
        kept = 0
        while kept < per_level:
            g = [[0 if rng.random() < wall else rng.randint(1, top) for _ in range(n)] for _ in range(n)]
            g[0][0] = g[-1][-1] = 1
            k = divmod(rng.randrange(1, n * n - 1), n)
            draft = Map(level, tuple(map(tuple, g)), k, 0)
            first, second = cheapest_leg(draft, (0, 0), k), cheapest_leg(draft, k, draft.goal)
            if first and second and (draft.cells, k) not in seen:
                seen.add((draft.cells, k))
                out.append(Map(level, draft.cells, k, first[0] + second[0]))
                kept += 1
    return out


def all_maps() -> list[Map]:
    """Maps 0 to 59 are the three main levels, 60 to 119 the small ones."""
    return maps() + maps(60, 2612, SMALL)
