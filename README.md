# Fastest Answer

Three Claude agents receive the same task and race to answer it. The main task is a weighted grid: return the cheapest route from the top left to the bottom right that passes through a checkpoint. A coordinator picks one answer. Every race is one Sentry trace, and the same milliseconds go to a local run file that feeds the report and the replay page.

The [replay page](https://fastest-answer.vercel.app) shows every race of the runs described in the [DEV post](https://dev.to/zzunkie/i-raced-three-ai-agents-for-the-fastest-answer-sentry-showed-that-one-was-enough-4jl8).

| Agent | Tools | Model calls |
|---|---|---|
| `fast` | `submit_route`, forced | 1 |
| `verified` | `check_route`, `submit_route` | up to 6 |
| `explorer` | `cheapest_leg`, `submit_route` | up to 6 |

Each map runs under six settings:

| Setting | Which answer is picked | What happens to the other agents |
|---|---|---|
| `first_arrival.drain` | the first one to arrive | an open model call runs to its end |
| `first_verified.drain` | the first one that passes the rule check | an open model call runs to its end |
| `first_verified.abort` | the first one that passes the rule check | open model streams are closed |
| `wait_all.drain` | the cheapest legal route of all three | nothing to stop |
| `solo.drain` | the route of `explorer`, which runs alone behind the same rule check | nothing to stop |
| `solo_retry.drain` | the same, with one fresh attempt when no legal route came back | nothing to stop |

The 60 maps come from seed 1213: 20 each of 5×5, 7×7 and 9×9. Answers are graded against an exact solver after the coordinator has decided. The `cheapest_leg` tool uses the same solver for one leg at a time.

A second set of 60 maps, 3×3 cells from seed 2612, compares `first_verified.abort` with `solo_retry.drain`. On maps this small a single model call is often right.

The third task is SQL. Sixty questions (`questions.py`) ask about the [Chinook](https://github.com/lerocha/chinook-database) sample database in `data/` (its licence is next to it). Each agent sees the schema and submits one SQLite query:

| Agent | Tools |
|---|---|
| `fast` | `submit_query`, forced |
| `verified` | `run_query`, `submit_query` |
| `explorer` | `column_values`, `submit_query` |

The gate runs the query on a read-only connection. It must return rows and the requested number of columns within half a second. Grading compares the rows with those of a reference query. The settings are `first_verified.abort`, `solo_retry.drain` and `fast_retry.drain`, which is `fast` alone with one retry.

## Install

Python 3.12 or newer.

```
python -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

The tests need no account and no network. They run the real Sentry and Anthropic SDKs against servers on the loopback address.

## Run

A rehearsal with scripted answers, at no cost:

```
python -m fastest_answer run --model scripted --trace memory --out runs/rehearsal.jsonl
python -m fastest_answer report runs/rehearsal.jsonl
python -m fastest_answer viewer runs/rehearsal.jsonl -o runs/replay.html
```

Scripted numbers are made up. Real numbers need a model:

```
python -m fastest_answer run --model claude-haiku-5-5 --maps 6 --trace sentry --max-usd 0.50 --out runs/haiku.jsonl
python -m fastest_answer run --model claude-haiku-5-5 --maps 60 --reps 3 --trace sentry --max-usd 5 --out runs/haiku.jsonl
for s in solo retry small sql sqlfast; do
  python -m fastest_answer run --set $s --model claude-haiku-5-5 --maps 60 --reps 3 --trace sentry --max-usd 1 --out runs/$s.jsonl
done
python -m fastest_answer report runs/haiku.jsonl runs/solo.jsonl runs/retry.jsonl runs/small.jsonl runs/sql.jsonl runs/sqlfast.jsonl
```

`--set solo` and `--set retry` run the last two settings, `--set small` runs the small maps, and `--set sql` and `--set sqlfast` run the SQL questions. The second command continues the same file and skips races that are already in it. To split a run over several processes, give each one its own file and its own `--first-rep`. The run stops at the `--max-usd` limit, and after three races in a row in which every agent failed.

| Variable | Used by |
|---|---|
| `ANTHROPIC_API_KEY` | the Anthropic SDK. `ant auth login` works too ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)) |
| `SENTRY_DSN` | `--trace sentry` |

## Trace layout

```
invoke_agent coordinator            race.result, race.winner, race.decided_ms, race.overrun_ms, race.wasted_tokens, race.attempts
├─ select answer                    ends at the decision
│  └─ execute_tool gate             one per checked answer
├─ invoke_agent fast
│  ├─ chat claude-haiku-5-5         input, output and total tokens, time to first chunk
│  └─ execute_tool submit_route     arguments and result
├─ invoke_agent verified
│  └─ ...
└─ invoke_agent explorer
   └─ ...
```

All runs of one map in one repetition share a `gen_ai.conversation.id`.

Spans carry fixed names, integers, move strings, SQL queries and the identifiers above. `telemetry.py` rebuilds each span from an allowlist in `before_send_span` and checks the finished envelope again before it is sent. Scripted runs can only be sent to a loopback address.

## Terms in the report

- Decision: the moment the coordinator picks an answer.
- Time after decision: from the decision until the last agent stops.
- Wasted tokens: all input and output tokens of agents that were stopped, failed, or answered after the decision. Answers the coordinator read and turned down are not counted. A closed stream reports no final output count, so its output tokens are a lower bound.
