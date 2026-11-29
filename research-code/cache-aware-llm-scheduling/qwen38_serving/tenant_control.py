"""Replay the previous four-tenant bursts and value scheduled work with isolated timings."""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate_service


def jobs(repo, seed, shared):
    source = repo / "workloads" / "paired" / f"s{seed}-p{int(shared)}b1.json"
    rows = []
    primes = {}
    for r in json.loads(source.read_text())["requests"]:
        old = r["prompt_token_ids"]
        base = old[:-32] if r["shared_prefix"] else old
        prompt = (
            [70000 + old[0] - 18000]
            + (base * ((1535 + len(base) - 1) // len(base)))[:1535]
            + old
        )
        row = dict(
            row=r["request_id"],
            input_length=len(prompt),
            output_length=r["max_tokens"],
            prompt_token_ids=prompt,
            tenant=r["user"],
            timestamp=r["arrival"] * 1000,
        )
        rows.append(row)
        if r["shared_prefix"] and r["user"] not in primes:
            primes[r["user"]] = row | dict(
                row="prime-" + r["user"],
                prompt_token_ids=prompt[:-32],
                input_length=len(prompt) - 32,
                output_length=1,
            )
    return list(primes.values()), rows


async def run_controls(live, repo, root, frozen):
    if len(live.replicas) != 1:
        raise ValueError("independent tenant timings require a single engine")
    cost = frozen["cost"]
    rep = live.replicas[0]
    for seed in (0, 1):
        for shared in (True, False):
            folder = root / f"s{seed}-p{int(shared)}b1"
            if (folder / "comparison.json").is_file():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            warm, rows = jobs(repo, seed, shared)
            tenants = {str(r["row"]): r["tenant"] for r in rows}
            # qps chosen so replay preserves the original millisecond offsets without compression.
            qps = (
                (len(rows) - 1) * 1000 / (rows[-1]["timestamp"] - rows[0]["timestamp"])
            )
            modes = list(dict.fromkeys([frozen["mode"], "hybrid"]))
            measured = {}
            for mode in modes:
                p = folder / mode
                if not (p / "metrics.json").is_file():
                    await live.run(p, warm, rows, "shortest", mode, cost, qps)
                measured[mode] = [
                    json.loads(line)
                    for line in (p / "steps.jsonl").read_text().splitlines()
                ]
            # Obtain an independent cost for each observed query/context/prompt shape.
            by_shape = defaultdict(list)
            ref = folder / "isolated.jsonl"
            target = rep.directory / "tenant-reference.jsonl"
            start = target.stat().st_size if target.exists() else 0
            for r in rows:
                async with live.session.post(
                    rep.url + "/trial",
                    json=dict(
                        mode="fcfs",
                        log=target.name,
                        mixed_blocks=cost["mixed_blocks"],
                        limits=cost["limits"],
                    ),
                ) as resp:
                    resp.raise_for_status()
                if any(p["tenant"] == r["tenant"] for p in warm):
                    await live.replay(
                        [p for p in warm if p["tenant"] == r["tenant"]],
                        "shortest",
                        cost,
                    )
                await live.replay([r], "shortest", cost)
            with target.open() as f:
                f.seek(start)
                ref.write_text(f.read())
            for line in ref.read_text().splitlines():
                b = json.loads(line)
                if len(b["work"]) == 1:
                    rid, c, q, p, _ = b["work"][0]
                    if rid in tenants:
                        by_shape[q, c, p].append(1000 * b["duration"])
            # Reproduce only the interrupted paths for shapes absent from normal solo execution.
            for mode, steps in measured.items():
                paths = defaultdict(list)
                cuts = defaultdict(list)
                for b in steps:
                    for rid, pos in b["cuts"]:
                        cuts[rid].append(pos)
                    for rid, c, q, p, _ in b["work"]:
                        paths[rid].append((q, c, p))
                for r in rows:
                    rid = str(r["row"])
                    if not cuts[rid] or not set(paths[rid]) - by_shape.keys():
                        continue
                    target = rep.directory / "interrupted-reference.jsonl"
                    off = target.stat().st_size if target.exists() else 0
                    async with live.session.post(
                        rep.url + "/trial",
                        json=dict(
                            mode="fcfs",
                            log=target.name,
                            mixed_blocks=cost["mixed_blocks"],
                            limits=cost["limits"],
                        ),
                    ) as response:
                        response.raise_for_status()
                    cached = paths[rid][0][1]
                    if cached:
                        prime = r | dict(
                            row="reference-prime",
                            prompt_token_ids=r["prompt_token_ids"][: cached + 1],
                            input_length=cached + 1,
                            output_length=1,
                        )
                        await live.replay([prime], "shortest", cost)
                    from runtime import control

                    control(
                        rep.directory,
                        "reference",
                        target.name,
                        cost["mixed_blocks"],
                        **cost["limits"],
                        cuts=cuts[rid],
                    )
                    await live.replay([r], "shortest", cost)
                    with target.open() as stream:
                        stream.seek(off)
                        samples = stream.read()
                    with (folder / "interrupted.jsonl").open("a") as archive:
                        archive.write(samples)
                    for line in samples.splitlines():
                        b = json.loads(line)
                        if len(b["work"]) == 1 and b["work"][0][0] == rid:
                            _, c, q, p, _ = b["work"][0]
                            by_shape[q, c, p].append(1000 * b["duration"])
            costs = {shape: statistics.median(v) for shape, v in by_shape.items()}
            result = {}
            for mode, steps in measured.items():
                raw = json.loads((folder / mode / "requests.json").read_text())
                requests = [
                    dict(
                        user=tenants[r["id"]],
                        weight=1.0,
                        submitted_s=r["arrival_s"],
                        finished_s=r["token_times_s"][-1],
                    )
                    for r in raw
                ]
                batches = [
                    dict(
                        completed_at=b["completed_at"],
                        work=[
                            dict(
                                user=tenants[rid],
                                query_tokens=q,
                                context_tokens=c,
                                prompt_tokens=p,
                            )
                            for rid, c, q, p, _ in b["work"]
                        ],
                    )
                    for b in steps
                ]
                start = json.loads((folder / mode / "metrics.json").read_text())[
                    "start_monotonic"
                ]
                missing = sorted(
                    {
                        (w["query_tokens"], w["context_tokens"], w["prompt_tokens"])
                        for b in batches
                        for w in b["work"]
                    }
                    - set(costs)
                )
                if missing:
                    result[mode] = dict(missing_isolated_shapes=missing)
                else:
                    services, gap = evaluate_service(requests, batches, costs, start)
                    result[mode] = dict(
                        tenant_reference_service_ms=services,
                        max_backlogged_service_gap_ms=gap,
                    )
            (folder / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
