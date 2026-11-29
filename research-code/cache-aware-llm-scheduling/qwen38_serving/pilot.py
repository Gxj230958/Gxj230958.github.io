"""Short live ablation on chronological trace rows, separate from held-out windows."""

import argparse
import asyncio
import json
from pathlib import Path
from cluster import cluster
from replay import StreamStudy
from traces import window


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--traces", required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seqs", type=int, default=8)
    p.add_argument(
        "--family", choices=("conversation", "toolagent"), default="conversation"
    )
    p.add_argument("--coefficients", type=Path)
    p.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse the four policy arms for a paired repeat.",
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    warm, rows = window(args.traces, args.family, "calibrate", 0, warm=4, measured=12)
    cost = dict(
        block=1536,
        affinity_slack=2,
        launch_s=0.07,
        prefill_s=0.00022,
        decode_s=0.011,
        mixed_s=0.001,
        mixed_blocks=[2] * 6,
    )
    if args.coefficients:
        cost = json.loads(args.coefficients.read_text())
    (args.output / "experiment.json").write_text(
        json.dumps(
            dict(
                family=args.family,
                split="calibrate",
                measured_requests=len(rows),
                warm_requests=len(warm),
                pairs=args.pairs,
                reverse=args.reverse,
                cost=cost,
            ),
            indent=2,
        )
        + "\n"
    )
    async with cluster(args) as urls, StreamStudy(urls) as live:
        from correctness import verify_replicas

        verified = await verify_replicas(live, args.model)
        (args.output / "correctness.json").write_text(
            json.dumps(verified, indent=2) + "\n"
        )
        arms = [
            ("fcfs", "affinity"),
            ("hybrid", "affinity"),
            ("fcfs", "cost"),
            ("hybrid", "cost"),
        ]
        for mode, route in reversed(arms) if args.reverse else arms:
            out = await live.run(
                args.output / (mode + "-" + route), warm, rows, route, mode, cost
            )
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
