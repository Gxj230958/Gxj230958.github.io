"""Verify concurrent cold and warm output across the selected physical TP2 replicas."""

import argparse
import asyncio
import json
from pathlib import Path
from cluster import cluster
from correctness import verify_replicas, prompts
from replay import StreamStudy


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--coefficients", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.seqs = 16
    args.output.mkdir(parents=True, exist_ok=False)
    async with cluster(args) as urls, StreamStudy(urls) as live:
        verified = await verify_replicas(live, args.model)
        (args.output / "correctness.json").write_text(
            json.dumps(verified, indent=2) + "\n"
        )
        cost = json.loads(args.coefficients.read_text())
        base = prompts(args.model)[0]
        rows = []
        for i in range(2 * len(urls)):
            ids = [40000 + i] + base
            rows.append(
                dict(
                    row=i,
                    prompt_token_ids=ids,
                    input_length=len(ids),
                    output_length=6,
                    timestamp=0,
                )
            )
        directory = args.output / "routed"
        await live.run(directory, [], rows, "cost", "hybrid", cost)
        records = json.loads((directory / "requests.json").read_text())
        used = sorted({r["replica"] for r in records})
        if used != list(range(len(urls))):
            raise RuntimeError(f"routed smoke only exercised replicas {used}")
        (args.output / "verified.json").write_text(
            json.dumps(
                dict(
                    pairs=args.pairs,
                    replicas=used,
                    concurrent_cold_warm_requests=2 * len(urls),
                    routed_requests=len(records),
                    generated_tokens=sum(sum(map(len, r["outputs"])) for r in verified)
                    + sum(r["output_tokens"] for r in records),
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    asyncio.run(main())
