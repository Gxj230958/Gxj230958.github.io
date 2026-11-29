"""Calibrate real TP-to-TP host-staged copies and replay cache placement policies."""

import argparse
import asyncio
import gzip
import json
import signal
from pathlib import Path
from statistics import geometric_mean, median
import tempfile
import time

from cluster import cluster
from correctness import prompts
from placement import Placement
from replay import StreamStudy
from study import save, measure
from traces import window


async def fetch(live, i, ids, key=None, limit=6):
    body = dict(id="probe", ids=ids, limit=limit)
    if key is not None:
        body["checkpoint_key"] = key
    start = time.perf_counter()
    values = []
    async with live.session.post(live.urls[i] + "/generate", json=body) as r:
        r.raise_for_status()
        async for line in r.content:
            new, hit = json.loads(line)
            if not values:
                ttft = time.perf_counter() - start
                first = hit
            values.extend(new)
    return dict(tokens=values, cached=first, ttft_s=ttft)


async def calibrate(live, model, out):
    base, branch, _ = prompts(model)
    source = base[:1536] * 4
    measurements = []
    for n in (512, 1536, 3072, 6144):
        prefix = source[:n]
        tail = branch[1536:]
        for ri in range(3):
            for url in live.urls[:2]:
                async with live.session.post(
                    url + "/trial",
                    json=dict(mode="fcfs", log="probe.jsonl", mixed_blocks=[None] * 6),
                ) as r:
                    r.raise_for_status()
            with tempfile.TemporaryDirectory(
                dir="/dev/shm", prefix="q38-copy-"
            ) as temp:
                manager = Placement(live, "dynamic", temp)
                manager.entries["probe"] = dict(ids=prefix, count=n)
                cold = await fetch(live, 1, prefix + tail)
                async with live.session.post(
                    live.urls[1] + "/trial",
                    json=dict(mode="fcfs", log="probe.jsonl", mixed_blocks=[None] * 6),
                ) as r:
                    r.raise_for_status()
                cap = await manager.operation(0, "probe", "capture")
                export = await manager.operation(0, "probe", "export")
                imp = await manager.operation(1, "probe", "import")
                got = await fetch(live, 1, prefix + tail, "probe")
                if (
                    got["tokens"] != cold["tokens"]
                    or got["cached"] != n
                    or cold["cached"]
                ):
                    raise ValueError((n, got, cold))
                measurements.append(
                    dict(
                        length=n,
                        repeat=ri,
                        bytes=sum(manager.entries["probe"]["sizes"]),
                        cold_ttft_s=cold["ttft_s"],
                        restored_ttft_s=got["ttft_s"],
                        export_s=export,
                        import_s=imp,
                        capture_s=cap,
                        ranks=manager.events,
                        token_ids=got["tokens"],
                    )
                )
                save(out / "transfer.json", measurements)
    return {
        str(n): median(x["import_s"] for x in measurements if x["length"] == n)
        for n in (512, 1536, 3072, 6144)
    }


async def loaded_transfers(live, model, out, screen):
    import numpy as np

    base, branch, short = prompts(model)
    data = []
    plan = [
        (n, d)
        for n in ((512, 6144) if screen else (512, 1536, 3072, 6144))
        for d in ((4,) if screen else (1, 4))
    ]
    for n, d in plan:
        prefix = (base[:1536] * 4)[:n]
        for repeat in range(1 if screen else 3):
            with tempfile.TemporaryDirectory(
                dir="/dev/shm", prefix="q38-busy-"
            ) as temp:
                manager = Placement(live, "dynamic", temp)
                manager.entries["probe"] = dict(ids=prefix, count=n)
                results = {}
                for policy in ("cold", "import"):
                    for url in live.urls[:2]:
                        async with live.session.post(
                            url + "/trial",
                            json=dict(
                                mode="fcfs",
                                log="mixed-probe.jsonl",
                                mixed_blocks=[None] * 6,
                            ),
                        ) as response:
                            response.raise_for_status()
                    if policy == "import":
                        await manager.operation(0, "probe", "capture")
                        await manager.operation(0, "probe", "export")
                    first = [asyncio.Event() for _ in range(d)]

                    async def background(i):
                        stamps = []
                        async with live.session.post(
                            live.urls[1] + "/generate",
                            json=dict(
                                id=f"decode-{i}", ids=[100 + i] + short, limit=192
                            ),
                        ) as response:
                            response.raise_for_status()
                            async for line in response.content:
                                frame, _ = json.loads(line)
                                if len(frame) != 1:
                                    raise ValueError("merged background token frames")
                                stamps.append(time.perf_counter())
                                first[i].set()
                        return stamps

                    workers = [asyncio.create_task(background(i)) for i in range(d)]
                    await asyncio.gather(*(e.wait() for e in first))
                    begin = time.perf_counter()
                    duration = (
                        await manager.operation(1, "probe", "import")
                        if policy == "import"
                        else 0.0
                    )
                    probe = await fetch(
                        live,
                        1,
                        prefix + branch[1536:],
                        "probe" if policy == "import" else None,
                    )
                    end = time.perf_counter()
                    stamps = await asyncio.gather(*workers)
                    intervals = [
                        b - a
                        for seq in stamps
                        for a, b in zip(seq, seq[1:])
                        if b >= begin and a <= end
                    ]
                    results[policy] = dict(
                        probe=probe,
                        import_s=duration,
                        intervals=len(intervals),
                        background_active_at_end=sum(s[-1] >= end for s in stamps),
                        p95_background_itl_s=float(np.percentile(intervals, 95)),
                    )
                if (
                    results["cold"]["probe"]["tokens"]
                    != results["import"]["probe"]["tokens"]
                ):
                    raise ValueError("loaded transfer changed the probe output")
                data.append(
                    dict(length=n, concurrent_decodes=d, repeat=repeat, **results)
                )
                save(out / "mixed-transfer.json", data)


async def select_reference(live, args, root, costs, arms, frozen):
    from study import FAMILIES

    path = root / "reference.json"
    if path.is_file():
        return tuple(json.loads(path.read_text())["arm"])
    scores = {}
    for name, mode, route, policy in arms[:3]:
        scores[name] = {}
        for family in FAMILIES:
            trace = window(args.traces, family, "validate", 0)
            m = await measure(
                live,
                root / "reference" / name / family,
                trace,
                route,
                mode,
                costs | {"checkpoint_policy": policy},
                1.2 * frozen["capacity"][family],
            )
            scores[name][family] = m

    def score(arm):
        name = arm[0]
        for family in FAMILIES:
            a, b = scores["baseline"][family], scores[name][family]
            if b["merged_frames"] or any(
                b[k] is None or a[k] is None or b[k] > 1.05 * a[k]
                for k in ("p95_ttft_s", "p95_itl_s")
            ):
                return -1.0
        return geometric_mean(
            scores[name][f]["output_tokens_s"]
            / scores["baseline"][f]["output_tokens_s"]
            for f in FAMILIES
        )

    best = max(arms[:3], key=score)
    if score(best) < 0:
        raise ValueError(
            "validation samples have no eligible reference with individual streaming frames"
        )
    save(path, dict(arm=best, scores=scores))
    return best


async def tenant_comparison(live, root, costs, frozen):
    from tenant_control import jobs
    import numpy as np

    for seed in (0, 1):
        for shared in (False, True):
            warm, rows = jobs(Path(__file__).resolve().parents[1], seed, shared)
            folder = root / "tenants" / f"seed-{seed}-shared-{int(shared)}"
            qps = (
                1000 * (len(rows) - 1) / (rows[-1]["timestamp"] - rows[0]["timestamp"])
            )
            groups = {str(r["row"]): r["tenant"] for r in rows}
            results = {}
            for name, mode, route, policy in (
                ("baseline", frozen["mode"], frozen["router"], None),
                ("combined", "hybrid", "cost", "dynamic"),
            ):
                path = folder / name
                await measure(
                    live,
                    path,
                    (warm, rows),
                    route,
                    mode,
                    costs | {"checkpoint_policy": policy},
                    qps,
                )
                records = json.loads((path / "requests.json").read_text())
                results[name] = {}
                for tenant in sorted(set(groups.values())):
                    group = [r for r in records if groups[r["id"]] == tenant]
                    results[name][tenant] = dict(
                        p95_ttft_s=float(
                            np.percentile(
                                [r["token_times_s"][0] - r["arrival_s"] for r in group],
                                95,
                            )
                        ),
                        output_tokens=sum(r["output_tokens"] for r in group),
                        first_arrival_s=min(r["arrival_s"] for r in group),
                        last_completion_s=max(r["token_times_s"][-1] for r in group),
                    )
            save(folder / "tenant-latency.json", results)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--traces", required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--coefficients",
        type=Path,
        default=Path(__file__).with_name("results") / "coefficients.json",
    )
    p.add_argument(
        "--families",
        nargs="+",
        choices=("conversation", "toolagent"),
        default=["conversation", "toolagent"],
    )
    p.add_argument(
        "--frozen",
        type=Path,
        help="Use engine configuration and offered rates from the matched baseline validation.",
    )
    p.add_argument(
        "--prepared-trace",
        type=Path,
        help="Task-disjoint real-text JSONL requests with token IDs.",
    )
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--screen",
        action="store_true",
        help="Paired on-device screen on validation rows; kept separate from the frozen test.",
    )
    p.add_argument(
        "--calibration",
        type=Path,
        help="Reuse import timings from an earlier TP2 transfer measurement.",
    )
    p.add_argument(
        "--capacity-sweep",
        action="store_true",
        help="Measure request rate subject to both tail-latency constraints.",
    )

    p.add_argument(
        "--methods",
        nargs="+",
        choices=("baseline", "joint", "static", "placement", "combined"),
        help="Select pilot arms for a paired repeat.",
    )
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--seqs", type=int, default=16)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    asyncio.get_running_loop().add_signal_handler(
        signal.SIGTERM, asyncio.current_task().cancel
    )
    identity = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "output"
    }
    identity["baseline"] = json.loads(args.frozen.read_text()) if args.frozen else None
    record = root / "experiment.json"
    if record.exists() and json.loads(record.read_text()) != identity:
        p.error("the output directory belongs to a different configuration")
    save(record, identity)
    args.checkpoints = True
    if len(args.pairs) < 2:
        p.error("two TP2 replicas are required for transfer calibration")
    frozen = json.loads(args.frozen.read_text()) if args.frozen else None
    if frozen and frozen["replicas"] != len(args.pairs):
        p.error("frozen baseline has a different replica count")
    if frozen and bool(frozen.get("graph")) != args.graph:
        p.error("baseline and candidate must use the same graph mode")
    if args.capacity_sweep and not frozen:
        p.error("a capacity sweep requires the validated baseline rates")
    if args.screen and frozen:
        p.error("the validation screen and frozen study are separate experiments")
    costs = (
        frozen["cost"].copy() if frozen else json.loads(args.coefficients.read_text())
    )
    args.output = Path(tempfile.mkdtemp(prefix="engines-", dir=root))
    async with cluster(args) as urls, StreamStudy(urls) as live:
        if args.calibration:
            records = json.loads(args.calibration.read_text())
            costs["import_seconds"] = {
                str(n): median(r["import_s"] for r in records if r["length"] == n)
                for n in (512, 1536, 3072, 6144)
            }
            save(root / "transfer.json", records)
        else:
            costs["import_seconds"] = await calibrate(live, args.model, root)
        if args.screen or frozen:
            await loaded_transfers(live, args.model, root, args.screen)
        records = json.loads((root / "transfer.json").read_text())
        costs["prefix_savings"] = {
            str(n): median(
                r["cold_ttft_s"] - r["restored_ttft_s"]
                for r in records
                if r["length"] == n
            )
            for n in (512, 1536, 3072, 6144)
        }
        mode = frozen["mode"] if frozen else "fcfs"
        route = frozen["router"] if frozen else "affinity"
        arms = [
            ("baseline", mode, route, None),
            ("joint", "hybrid", "cost", None),
            ("static", mode, route, "static"),
            ("placement", mode, "cost", "dynamic"),
            ("combined", "hybrid", "cost", "dynamic"),
        ]
        if frozen:
            incumbent = await select_reference(live, args, root, costs, arms, frozen)
            native = ("native", *arms[0][1:])
            alternatives = [
                native if arm[0] == "baseline" else arm
                for arm in arms
                if arm[0] != incumbent[0]
            ]
            arms = [("baseline", *incumbent[1:]), *alternatives]
            frozen = frozen | {"winner": frozen["winner"] + "/" + incumbent[0]}
        if not frozen:
            arms = [a for a in arms if a[0] != "placement"]
        if args.screen:
            arms = [a for a in arms if a[0] in ("baseline", "static", "combined")]
        if args.methods:
            if frozen:
                p.error("the frozen study requires all methods")
            arms = [arm for arm in arms if arm[0] in args.methods]
        if args.reverse:
            arms.reverse()
        for family in args.families:
            for w in range(8 if frozen else 1):
                trace = window(
                    args.traces,
                    family,
                    "test" if frozen else ("validate" if args.screen else "calibrate"),
                    w,
                    warm=64 if frozen else (8 if args.screen else 4),
                    measured=256 if frozen else (32 if args.screen else 12),
                )
                for load, mult in (
                    [("normal", 0.8), ("backlog", 1.2)] if frozen else [("burst", None)]
                ):
                    qps = mult * frozen["capacity"][family] if frozen else None
                    for repeat in range(2 if (frozen or args.screen) else 1):
                        cycle = arms[w % len(arms) :] + arms[: w % len(arms)]
                        for name, local, router, placement in (
                            reversed(cycle) if repeat else cycle
                        ):
                            path = root / family / f"w{w}" / load / f"r{repeat}" / name
                            await measure(
                                live,
                                path,
                                trace,
                                router,
                                local,
                                costs | {"checkpoint_policy": placement},
                                qps,
                            )
            if frozen:
                trace = window(args.traces, family, "test", 0)
                for name, local, router, placement in (
                    a for a in arms if a[0] in ("baseline", "combined")
                ):
                    await measure(
                        live,
                        root / "private" / family / name,
                        trace,
                        router,
                        local,
                        costs | {"checkpoint_policy": placement},
                        1.2 * frozen["capacity"][family],
                        private=True,
                    )
            if args.capacity_sweep:
                trace = window(args.traces, family, "validate", 0)
                reference = await measure(
                    live,
                    root / "capacity" / family / "anchor",
                    trace,
                    route,
                    mode,
                    costs,
                    0.8 * frozen["capacity"][family],
                )
                limits = {k: 1.05 * reference[k] for k in ("p95_ttft_s", "p95_itl_s")}
                capacities = {}
                for name, local, router, placement in arms:
                    passing = []
                    for scale in (0.6, 0.8, 1.0, 1.2, 1.4):
                        rate = scale * frozen["capacity"][family]
                        m = await measure(
                            live,
                            root / "capacity" / family / name / str(scale),
                            trace,
                            router,
                            local,
                            costs | {"checkpoint_policy": placement},
                            rate,
                        )
                        if not m["merged_frames"] and all(
                            m[k] is not None and m[k] <= v for k, v in limits.items()
                        ):
                            passing.append(dict(offered=rate, achieved=m["request_s"]))
                    capacities[name] = max(
                        passing, key=lambda x: x["offered"], default=None
                    )
                save(
                    root / "capacity" / family / "rates.json",
                    dict(limits=limits, maximum_passing=capacities),
                )
        if frozen or args.screen:
            await tenant_comparison(
                live, root, costs, frozen or dict(mode=mode, router=route)
            )
        if args.prepared_trace:
            opener = gzip.open if args.prepared_trace.suffix == ".gz" else open
            with opener(args.prepared_trace, "rt") as stream:
                rows = [json.loads(s) for s in stream]
            if args.screen:
                rows = [r for r in rows if r["turn"] < 2]
            for name, local, router, placement in arms:
                await measure(
                    live,
                    root / "swe-smith" / name,
                    (
                        [r for r in rows if r["partition"] == "warm"],
                        [r for r in rows if r["partition"] == "test"],
                    ),
                    router,
                    local,
                    costs | {"checkpoint_policy": placement},
                )
    save(
        root / "configuration.json",
        dict(
            pairs=args.pairs,
            graph=args.graph,
            screen=args.screen,
            calibration=str(args.calibration) if args.calibration else None,
            frozen=frozen,
            costs=costs,
            arms=arms,
        ),
    )


if __name__ == "__main__":
    asyncio.run(main())
