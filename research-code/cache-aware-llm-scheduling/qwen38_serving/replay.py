"""Replay equal arrivals and measure per-token receipt at one streaming client."""

import asyncio
import json
from pathlib import Path
import time

import aiohttp
import numpy as np
from router import Replica, select
from traces import tokens


def prefix_encoder():
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash

    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)

    def encode(ids, block):
        chain = []
        prev = None
        for first in range(0, len(ids) - block, block):
            prev = hash_block_tokens(hash_fn, prev, ids[first : first + block], None)
            chain.append(prev.hex())
        return chain

    return encode


class StreamStudy:
    def __init__(self, urls):
        self.urls = urls
        self.encode = prefix_encoder()
        self.placement = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=None),
        )
        self.replicas = []
        try:
            for url in self.urls:
                async with self.session.get(url + "/health") as resp:
                    resp.raise_for_status()
                    cfg = await resp.json()
                self.replicas.append(Replica(url, cfg["directory"]))
        except BaseException:
            await self.session.close()
            raise
        return self

    async def __aexit__(self, *_):
        await self.session.close()

    async def replay(self, rows, route, cost, qps=None, private=False):
        # Preparing synthetic inputs from redacted trace data is outside the serving path.
        payload = [
            (
                r,
                r["prompt_token_ids"]
                if "prompt_token_ids" in r
                else tokens(r, private),
            )
            for r in rows
        ]
        offsets = [(r["timestamp"] - rows[0]["timestamp"]) / 1000.0 for r in rows]
        scale = (len(rows) - 1) / (qps * offsets[-1]) if qps and offsets[-1] else 0.0
        done = {r["row"]: asyncio.Event() for r in rows if "predecessor" in r}
        start = time.perf_counter()

        async def request(i):
            row, ids = payload[i]
            rid = str(row["row"])
            release = start + offsets[i] * scale
            await asyncio.sleep(max(0.0, release - time.perf_counter()))
            if row.get("predecessor") in done:
                await done[row["predecessor"]].wait()
                release = max(release, time.perf_counter())
            route_start = time.perf_counter()
            hashes = self.encode(ids, cost["block"])
            key, move = None, False
            if self.placement:
                idx, uncached, key, move = await self.placement.choose(
                    ids, hashes, route, cost
                )
            else:
                idx, uncached = select(self.replicas, hashes, len(ids), route, cost)
            replica = self.replicas[idx]
            projected = max(
                (n for n, _ in replica.projected_prefixes(hashes)), default=0
            )
            replica.reserve(rid, hashes, len(ids), uncached, cost)
            route_time = time.perf_counter() - route_start
            body = dict(id=rid, ids=ids, limit=row["output_length"])
            if key is not None:
                body["checkpoint_key"] = key
            if "tenant" in row:
                body["tenant"] = row["tenant"]
            times, counts = [], []
            hit = None
            try:
                if self.placement and idx in self.placement.moving:
                    await self.placement.ready(idx)
                async with self.session.post(
                    replica.url + "/generate", json=body
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.content:
                        now = time.perf_counter()
                        generated, cached = json.loads(line)
                        if not times:
                            replica.begin_decode(rid)
                            hit = cached
                        times.append(now - start)
                        counts.append(len(generated))
                        if self.placement:
                            self.placement.output(idx, rid, len(generated))
            finally:
                if self.placement:
                    self.placement.finish(idx, rid)
                replica.finish(rid)
            if sum(counts) != row["output_length"]:
                raise ValueError(f"incomplete generation for {rid}")
            if row["row"] in done:
                done[row["row"]].set()
            return dict(
                id=rid,
                replica=idx,
                input_tokens=len(ids),
                output_tokens=sum(counts),
                checkpoint=key,
                imported=move,
                predicted_cached=len(ids) - uncached,
                in_flight_prefix_tokens=projected * cost["block"],
                cached=hit,
                route_s=route_time,
                arrival_s=release - start,
                token_times_s=times,
                frame_sizes=counts,
            )

        finished = await asyncio.gather(*(request(i) for i in range(len(rows))))
        return finished, time.perf_counter() - start, start

    async def run(self, folder, warm, rows, route, mode, cost, qps=None, private=False):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        label = (
            folder.resolve().as_posix().strip("/").replace("/", "-")[-160:] + ".jsonl"
        )
        for r in self.replicas:
            async with self.session.post(
                r.url + "/trial",
                json=dict(
                    mode=mode,
                    log=label,
                    mixed_blocks=cost["mixed_blocks"],
                    limits=cost.get("limits", {}),
                    accounting=cost.get("accounting"),
                ),
            ) as resp:
                resp.raise_for_status()
        self.placement = None
        if warm:
            await self.replay(warm, route, cost, qps, private)
        setup = 0.0
        if cost.get("checkpoint_policy"):
            from placement import Placement
            import tempfile

            staging = tempfile.TemporaryDirectory(
                dir="/dev/shm", prefix="q38-checkpoints-"
            )
            self.placement = Placement(self, cost["checkpoint_policy"], staging.name)
            begin = time.perf_counter()
            await self.placement.prepare(warm, private, cost)
            setup = time.perf_counter() - begin
        offsets = []
        for r in self.replicas:
            log = r.directory / label
            offsets.append(log.stat().st_size if log.exists() else 0)
        records, elapsed, start = await self.replay(rows, route, cost, qps, private)
        itl = [v for r in records for v in np.diff(r["token_times_s"])]
        ttft = [r["token_times_s"][0] - r["arrival_s"] for r in records]
        merged = sum(n > 1 for r in records for n in r["frame_sizes"])
        summary = dict(
            requests=len(rows),
            replicas=len(self.replicas),
            route=route,
            mode=mode,
            qps=qps,
            start_monotonic=start,
            elapsed_s=elapsed,
            output_tokens_s=sum(r["output_tokens"] for r in records) / elapsed,
            request_s=len(rows) / elapsed,
            p95_ttft_s=float(np.percentile(ttft, 95)),
            p95_itl_s=float(np.percentile(itl, 95)) if itl and not merged else None,
            merged_frames=merged,
            initial_hits=sum((r["cached"] or 0) > 0 for r in records),
            output_tokens=sum(r["output_tokens"] for r in records),
        )
        if self.placement:
            summary["setup_s"] = setup
            summary["output_tokens_s_including_setup"] = summary["output_tokens"] / (
                elapsed + setup
            )
            for rep in self.replicas:
                async with self.session.post(
                    rep.url + "/checkpoint", json={"op": "timings"}
                ) as resp:
                    resp.raise_for_status()
                    self.placement.events.append(
                        dict(op="timings", replica=rep.url, ranks=await resp.json())
                    )
            (folder / "checkpoint-operations.json").write_text(
                json.dumps(self.placement.events, indent=2) + "\n"
            )
            staging.cleanup()
        with (folder / "steps.jsonl").open("w") as out:
            for index, (r, offset) in enumerate(zip(self.replicas, offsets)):
                log = r.directory / label
                if log.exists():
                    with log.open() as src:
                        src.seek(offset)
                        for line in src:
                            out.write(
                                json.dumps(
                                    json.loads(line) | {"replica": index},
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
        if self.placement:
            events = [
                json.loads(line)
                for line in (folder / "steps.jsonl").read_text().splitlines()
            ]
            summary["checkpoint_hit_tokens"] = sum(
                sum(e.get("checkpoint_restores", {}).values()) for e in events
            )
        from diagnostics import batch_stats

        summary.update(
            batch_stats(
                folder / "steps.jsonl",
                rows,
                records,
                elapsed,
                cost["block"],
                self.encode,
                private,
            )
        )
        (folder / "requests.json").write_text(
            json.dumps(records, separators=(",", ":")) + "\n"
        )
        (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
