"""Calibrate, select a baseline, and evaluate fixed policies on disjoint trace windows."""

import argparse
import asyncio
import itertools
import json
from math import log
from pathlib import Path

from cluster import cluster
from correctness import verify_replicas
from fit import fit
from replay import StreamStudy
from traces import window

FAMILIES = ("conversation", "toolagent")
LOADS = {"normal": 0.8, "backlog": 1.2}
INITIAL = dict(
    block=1536,
    launch_s=0.07,
    prefill_s=0.00022,
    decode_s=0.011,
    mixed_s=0.001,
    mixed_blocks=[8] * 6,
    affinity_slack=2,
)


def save(path, obj):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(obj, indent=2) + "\n")
    partial.replace(path)


async def measure(live, path, trace, route, mode, cost, qps=None, private=False):
    if (path / "metrics.json").is_file():
        return json.loads((path / "metrics.json").read_text())
    if path.exists():
        import time

        path.rename(path.with_name(path.name + f".partial-{time.time_ns()}"))
    result = await live.run(path, *trace, route, mode, cost, qps, private)
    print(path, result["output_tokens_s"], flush=True)
    return result


async def calibrate(args, live, root):
    paths = [root / ("cal-" + f) for f in FAMILIES]
    for family, path in zip(FAMILIES, paths):
        rows = window(args.traces, family, "calibrate", 0)
        await measure(live, path, rows, "shortest", "fcfs", INITIAL)
    save(root / "calibration.json", fit(paths))


async def validate(args, live, root):
    costs = json.loads((root / "calibration.json").read_text())
    choices = []
    routers = ["shortest"] if len(live.replicas) == 1 else ["shortest", "affinity"]
    for mode, router, slots, budget in itertools.product(
        ("fcfs", "profiled", "weighted_system"), routers, (8, 16), (3072, 12288)
    ):
        slacks = (1, 4) if router == "affinity" else (2,)
        for slack in slacks:
            trial = costs | dict(
                limits=dict(slots=slots, budget=budget), affinity_slack=slack
            )
            code = f"{mode}-{router}-{slots}-{budget}-{slack}"
            scores = {}
            for family in FAMILIES:
                trace = window(args.traces, family, "validate", 0)
                scores[family] = await measure(
                    live,
                    root / "validation" / code / family,
                    trace,
                    router,
                    mode,
                    trial,
                )
            choices.append((code, mode, router, trial, scores))
    anchor = choices[0][-1]

    def score(c):
        return (
            sum(
                log(c[-1][f]["output_tokens_s"] / anchor[f]["output_tokens_s"])
                for f in FAMILIES
            )
            / 2
        )

    code, mode, router, costs, results = max(choices, key=score)
    save(
        root / "frozen.json",
        dict(
            replicas=len(live.replicas),
            winner=code,
            graph=getattr(args,"graph",False),
            mode=mode,
            router=router,
            cost=costs,
            capacity={f: results[f]["request_s"] for f in FAMILIES},
        ),
    )


async def evaluate(args, live, root):
    frozen = json.loads((root / "frozen.json").read_text())
    if frozen["replicas"] != len(live.replicas):
        raise ValueError("replica count differs from validation")
    mode, router, costs = frozen["mode"], frozen["router"], frozen["cost"]
    arms = [("baseline", mode, router), ("local", "hybrid", router)]
    if len(live.replicas) > 1:
        arms.extend([("routing", mode, "cost"), ("joint", "hybrid", "cost")])
    for family, index, load in itertools.product(FAMILIES, range(8), LOADS):
        trace = window(args.traces, family, "test", index)
        qps = frozen["capacity"][family] * LOADS[load]
        cycle = arms[index % len(arms) :] + arms[: index % len(arms)]
        for repeat in (0, 1):
            path = root / "held-out" / family / f"w{index}" / load / f"r{repeat}"
            for name, mode, router in cycle if repeat == 0 else reversed(cycle):
                await measure(live, path / name, trace, router, mode, costs, qps)
    # Matched private-prefix control, kept separate from the primary natural trace summary.
    for family in FAMILIES:
        trace = window(args.traces, family, "test", 0)
        for name, mode, router in (arms[0], arms[-1]):
            await measure(
                live,
                root / "private" / family / name,
                trace,
                router,
                mode,
                costs,
                frozen["capacity"][family] * LOADS["backlog"],
                private=True,
            )


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--traces", required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--phase", choices=("all", "calibrate", "validate", "test"), default="all"
    )
    p.add_argument("--graph", action="store_true")
    p.add_argument("--seqs", type=int, default=16, choices=(16,))
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = dict(
        model=str(Path(args.model).resolve()),
        traces=str(Path(args.traces).resolve()),
        pairs=args.pairs,
        context=32768,
        graph=args.graph,
        block=1536,
        seqs=args.seqs,
        budget=12288,
    )
    identity = root / "experiment.json"
    if identity.exists() and json.loads(identity.read_text()) != config:
        raise ValueError(
            "use a separate output directory for different experiment settings"
        )
    prerequisites = {"validate": "calibration.json", "test": "frozen.json"}
    if args.phase in prerequisites and not (root / prerequisites[args.phase]).is_file():
        raise SystemExit(f"{args.phase} requires {root / prerequisites[args.phase]}")
    if args.phase == "calibrate" and (root / "calibration.json").is_file():
        return
    if args.phase == "validate" and (root / "frozen.json").is_file():
        return
    save(identity, config)
    import tempfile

    args.output = Path(tempfile.mkdtemp(prefix="engines-", dir=root))
    async with cluster(args) as urls, StreamStudy(urls) as live:
        if not (root / "correctness.json").exists():
            save(root / "correctness.json", await verify_replicas(live, args.model))
        if (
            args.phase in ("all", "calibrate")
            and not (root / "calibration.json").exists()
        ):
            await calibrate(args, live, root)
        if args.phase in ("all", "validate") and not (root / "frozen.json").exists():
            await validate(args, live, root)
        if args.phase in ("all", "test"):
            if len(urls) == 1:
                from tenant_control import run_controls

                await run_controls(
                    live,
                    Path(__file__).resolve().parents[1],
                    root / "tenant-controls",
                    json.loads((root / "frozen.json").read_text()),
                )
            await evaluate(args, live, root)


if __name__ == "__main__":
    asyncio.run(main())
