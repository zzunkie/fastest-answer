import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .clock import run_virtual
from .models import PRICES, ClaudeModel, ScriptedModel
from .race import Config
from .report import check, report, table
from .runner import SETS, StopBatch, batch, read_runs


def run(args) -> int:
    scripted = args.model == "scripted"
    if not scripted and not args.max_usd:
        sys.exit("--max-usd is required with a paid model")
    tracer = None
    if args.trace != "off":
        from .telemetry import SentryTracer

        dsn = os.environ.get("SENTRY_DSN") if args.trace == "sentry" else None
        if args.trace == "sentry" and not dsn:
            sys.exit("set SENTRY_DSN")
        try:
            tracer = SentryTracer(args.model, dsn)
        except RuntimeError as exc:
            sys.exit(str(exc))
    model = ScriptedModel() if scripted else ClaudeModel(args.model)
    cfg = Config(agent_timeout=args.agent_timeout, tool_delay=0.003 if scripted else 0.0)
    job = batch(model, args.out, n_maps=args.maps, reps=args.reps, first_rep=args.first_rep,
                kind=args.set, tracer=tracer, cfg=cfg, max_usd=args.max_usd)
    code = 0
    try:
        (run_virtual if scripted and not args.realtime else asyncio.run)(job)
    except StopBatch as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        print("interrupted; run the same command to continue", file=sys.stderr)
        code = 130
    if tracer:
        c = tracer.flush()
        print(f"spans sent {c.sent}, lost {c.lost}, envelopes blocked {c.blocked}, tracer errors {c.tracer_errors} "
              f"{sorted(c.reasons)}", file=sys.stderr)
        code = code or (3 if c.lost or c.blocked or c.tracer_errors else 0)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(prog="fastest_answer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run races")
    r.add_argument("--model", choices=sorted(PRICES), default="scripted")
    r.add_argument("--maps", type=int, default=60)
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--first-rep", type=int, choices=range(10), default=0,
                   help="number of the first repetition, to split repetitions over processes")
    r.add_argument("--set", choices=SETS, default="race",
                   help="race: the four race settings; solo: explorer alone; retry: explorer alone with one retry; "
                        "small: the repaired race and retry on 60 small maps; sql: the same two on 60 SQL questions; sqlfast: fast alone with one retry on those questions")
    r.add_argument("--trace", choices=("off", "memory", "sentry"), default="off")
    r.add_argument("--out", required=True)
    r.add_argument("--max-usd", type=float, default=0.0)
    r.add_argument("--agent-timeout", type=float, default=60.0)
    r.add_argument("--realtime", action="store_true", help="play the scripted model at real speed")
    p = sub.add_parser("report", help="summarize a run file")
    p.add_argument("runs", nargs="+")
    p.add_argument("--json", action="store_true")
    v = sub.add_parser("viewer", help="write a self-contained replay page")
    v.add_argument("runs", nargs="+")
    v.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        return run(args)
    runs = [r for path in args.runs for r in read_runs(path)]
    broken = [(x["map"], x["arm"], check(x)) for x in runs if check(x)]
    if broken:
        sys.exit(f"inconsistent records: {broken[:3]}")
    if args.cmd == "report":
        rep = report(runs)
        print(json.dumps(rep, indent=1) if args.json else f"{rep['model']}, {rep['races']} races\n\n{table(rep)}")
    else:
        from .viewer import build

        Path(args.out).write_text(build(runs), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
