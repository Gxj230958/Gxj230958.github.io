"""Measure isolated costs for the query shapes executed by the four-tenant test."""

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import tempfile

from checkpoint_trial import fetch
from cluster import cluster
from placement import Placement
from replay import StreamStudy
from study import save
from tenant_control import evaluate_service, jobs


def load(path):
    return json.loads(path.read_text())


def shape(work):
    return (work[2], work[1], work[3])


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--pairs", nargs=1, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load(args.study / "configuration.json")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    args.graph = cfg["graph"]
    args.seqs = load(args.study / "experiment.json")["seqs"]
    args.checkpoints = True
    args.output = Path(tempfile.mkdtemp(prefix="engine-", dir=root))
    repo = Path(__file__).resolve().parents[1]
    trials = {}
    examples = {}
    for seed in (0, 1):
        for shared in (False, True):
            folder = args.study / "tenants" / f"seed-{seed}-shared-{int(shared)}"
            _, rows = jobs(repo, seed, shared)
            by_id = {str(r["row"]): r for r in rows}
            for arm in ("baseline", "combined"):
                d = folder / arm
                requests = load(d / "requests.json")
                batches = [
                    json.loads(s) for s in (d / "steps.jsonl").read_text().splitlines()
                ]
                path = {r["id"]: [] for r in requests}
                for b in batches:
                    for w in b["work"]:
                        path[w[0]].append(shape(w))
                for r in requests:
                    e = (
                        r["input_tokens"],
                        r["output_tokens"],
                        r["cached"] or 0,
                        tuple(path[r["id"]]),
                    )
                    examples.setdefault(e, by_id[r["id"]]["prompt_token_ids"])
                trials[str(d.relative_to(args.study))] = (
                    by_id,
                    requests,
                    batches,
                    load(d / "metrics.json")["start_monotonic"],
                )
    observed = defaultdict(list)
    async with cluster(args) as urls, StreamStudy(urls) as live:
        rep = live.replicas[0]
        for j, ((length, out, hit, expected), ids) in enumerate(examples.items()):
            if all(key in observed for key in expected):
                continue
            for repeat in range(3):
                label = f"solo-{j}-{repeat}.jsonl"
                async with live.session.post(
                    rep.url + "/trial",
                    json=dict(mode="fcfs", log=label, mixed_blocks=[None] * 6),
                ) as resp:
                    resp.raise_for_status()
                key = None
                if hit and hit % 1536 == 0:
                    await fetch(live, 0, ids[: hit + 1], limit=1)
                elif hit:
                    key = "isolated"
                    manager = Placement(live, "static", root)
                    manager.entries[key] = dict(ids=ids[:hit], count=hit)
                    await manager.operation(0, key, "capture")
                log = rep.directory / label
                offset = log.stat().st_size if log.exists() else 0
                result = await fetch(live, 0, ids, key, out)
                if (result["cached"] or 0) != hit:
                    raise ValueError(
                        f"isolated prefix differs for shape {length} {out} {hit}"
                    )
                with log.open() as src:
                    src.seek(offset)
                    for line in src:
                        b = json.loads(line)
                        if len(b["work"]) != 1:
                            raise ValueError("isolated batch contains another request")
                        observed[shape(b["work"][0])].append(1000 * b["duration"])
    costs = {k: median(v) for k, v in observed.items()}
    save(
        root / "shape-costs.json",
        [dict(shape=k, ms=v) for k, v in sorted(observed.items())],
    )
    results = {}
    for name, (by_id, requests, batches, start) in trials.items():
        events = sorted(batches, key=lambda b: b["completed_at"])
        wanted = {shape(w) for b in events for w in b["work"]}
        missing = sorted(wanted - costs.keys())
        if missing:
            results[name] = dict(missing_isolated_shapes=missing)
            continue
        rq = [
            dict(
                user=by_id[r["id"]]["tenant"],
                weight=1.0,
                submitted_s=r["arrival_s"],
                finished_s=r["token_times_s"][-1],
            )
            for r in requests
        ]
        work = [
            dict(
                completed_at=b["completed_at"],
                work=[
                    dict(
                        user=by_id[w[0]]["tenant"],
                        query_tokens=w[2],
                        context_tokens=w[1],
                        prompt_tokens=w[3],
                    )
                    for w in b["work"]
                ],
            )
            for b in events
        ]
        service, gap = evaluate_service(rq, work, costs, start)
        results[name] = dict(
            isolated_reference_service_ms=service, max_backlogged_service_gap_ms=gap
        )
    save(root / "fairness.json", results)


if __name__ == "__main__":
    asyncio.run(main())
