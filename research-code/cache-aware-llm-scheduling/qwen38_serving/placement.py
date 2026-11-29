"""Place measured hybrid prefix checkpoints across TP2 replicas."""

import asyncio
from collections import Counter, deque
from pathlib import Path
import time

from router import prefill_time, select
from traces import tokens


def warm_candidates(rows, private, lengths, limit):
    occurrences = {}
    for i, r in enumerate(rows):
        ids = r["prompt_token_ids"] if "prompt_token_ids" in r else tokens(r, private)
        for n in lengths:
            if len(ids) > n:
                occurrences.setdefault(tuple(ids[:n]), []).append(i)
    remaining = {p: idx for p, idx in occurrences.items() if len(idx) >= 2}
    covered = [0] * len(rows)
    choices = []
    for _ in range(min(len(remaining), limit)):

        def marginal(p):
            return sum(max(0, len(p) - covered[i]) for i in remaining[p])

        best = max(remaining, key=marginal)
        if marginal(best) == 0:
            break
        choices.append(best)
        for i in remaining.pop(best):
            covered[i] = max(covered[i], len(best))
    return choices


class Placement:
    def __init__(self, live, mode, directory):
        self.live = live
        self.mode = mode
        self.directory = Path(directory)
        self.resident = [None] * len(live.replicas)
        self.entries = {}
        self.moving = {}
        self.import_time = {}
        self.events = []
        self.hits = Counter()
        self.recent = deque()
        self.horizon = 64
        self.lengths = deque(maxlen=64)
        self.generated = [dict() for _ in live.replicas]

    async def operation(self, index, key, op):
        e = self.entries[key]
        directory = self.directory / key
        if op == "export":
            directory.mkdir()
        body = dict(
            key=key, op=op, ids=e["ids"], directory=str(directory), sizes=e.get("sizes")
        )
        begin = time.perf_counter()
        async with self.live.session.post(
            self.live.urls[index] + "/checkpoint", json=body
        ) as resp:
            resp.raise_for_status()
            ranks = await resp.json()
        sec = time.perf_counter() - begin
        self.events.append(
            dict(key=key, op=op, replica=index, seconds=sec, ranks=ranks)
        )
        if op == "export":
            e["sizes"] = [r["bytes"] for r in sorted(ranks, key=lambda r: r["rank"])]
        else:
            self.resident[index] = key
        return sec

    async def prepare(self, warm, private, cost):
        count = len(self.resident)
        self.horizon = max(1, len(warm))
        self.lengths.extend(r["output_length"] for r in warm)
        self.import_time.update(
            {int(k): v for k, v in cost.get("import_seconds", {}).items()}
        )
        static = self.mode == "static"
        prefixes = warm_candidates(
            warm,
            private,
            (512,) if static else (512, 1536, 3072, 6144),
            1 if static else count,
        )
        for i, prefix in enumerate(prefixes):
            key = str(i)
            self.entries[key] = dict(ids=list(prefix), count=len(prefix))
        if static and prefixes:
            await asyncio.gather(
                *(self.operation(i, "0", "capture") for i in range(count))
            )
        elif prefixes:

            async def seed(i):
                key = str(i)
                await self.operation(i, key, "capture")
                await self.operation(i, key, "export")

            await asyncio.gather(*(seed(i) for i in range(len(prefixes))))
            # A free slot incurs no displacement. Replicate when the observed
            # demand per destination pays back the measured host import.
            demand = Counter()
            for row in warm:
                ids = (
                    row["prompt_token_ids"]
                    if "prompt_token_ids" in row
                    else tokens(row, private)
                )
                matches = [
                    (e["count"], k)
                    for k, e in self.entries.items()
                    if ids[: e["count"]] == e["ids"]
                ]
                if matches:
                    demand[max(matches)[1]] += 1
            copies = Counter(k for k in self.resident if k is not None)
            for i in range(len(prefixes), count):

                def net(key):
                    n = self.entries[key]["count"]
                    saved = cost["prefix_savings"].get(str(n), 0.0)
                    return demand[key] * saved / (copies[key] + 1) - self.import_time[n]

                key = max(self.entries, key=net)
                if net(key) <= 0:
                    break
                await self.operation(i, key, "import")
                copies[key] += 1

    async def choose(self, ids, hashes, route, cost):
        if self.mode == "static":
            i, miss = select(self.live.replicas, hashes, len(ids), route, cost)
            key = self.resident[i]
            if (
                key is not None
                and miss == len(ids)
                and ids[:512] == self.entries[key]["ids"]
                and len(ids) > 512
            ):
                return i, miss - 512, key, False
            return i, miss, None, False
        matches = [
            (k, e["count"])
            for k, e in self.entries.items()
            if len(ids) > e["count"] and ids[: e["count"]] == e["ids"]
        ]
        choices = []
        for i, r in enumerate(self.live.replicas):
            moving = self.moving.get(i)
            resident = moving[0] if moving else self.resident[i]
            hit = cost["block"] * r.matches(hashes)
            d = len(r.decoding)
            queue = r.pending_seconds + cost["decode_s"] * d
            if self.lengths:
                typical = sum(self.lengths) / len(self.lengths)
                owed = len(r.pending) * typical
                for rid in r.decoding:
                    emitted = self.generated[i].get(rid, 0)
                    residual = [n - emitted for n in self.lengths if n > emitted]
                    owed += sum(residual) / len(residual) if residual else typical
                queue += cost["decode_s"] * owed
            if moving:
                queue += max(0.0, moving[1] - time.perf_counter())

            def add(n, key, move, overhead):
                t = queue + prefill_time(len(ids), n, d, cost) + overhead
                choices.append(((t, move, r.load, i), i, len(ids) - n, key, move))

            add(hit, None, False, 0)
            for blocks, eta in r.projected_prefixes(hashes):
                future = blocks * cost["block"]
                if future > hit:
                    predicted = (
                        max(queue, eta - time.monotonic())
                        + cost["launch_s"]
                        + prefill_time(len(ids), future, d, cost)
                    )
                    choices.append(
                        ((predicted, False, r.load, i), i, len(ids) - hit, None, False)
                    )
            for key, n in matches:
                if n <= hit:
                    continue
                if resident == key:
                    add(n, key, False, 0)
                elif not moving and not r.load and n in self.import_time:
                    # Import only into a quiescent destination. Include the demand
                    # displaced by replacing a more frequently used checkpoint.
                    old = self.resident[i]
                    displaced = 0
                    if old is not None and self.hits[old] > self.hits[key]:
                        displaced = prefill_time(self.entries[old]["count"], 0, 0, cost)
                    add(n, key, True, self.import_time[n] + displaced)
        _, i, miss, key, move = min(choices, key=lambda x: x[0])
        observed = [k for k, _ in matches]
        self.hits.update(observed)
        self.recent.append(observed)
        if len(self.recent) > self.horizon:
            self.hits.subtract(self.recent.popleft())
        if move:
            eta = time.perf_counter() + self.import_time[self.entries[key]["count"]]
            self.moving[i] = (
                key,
                eta,
                asyncio.create_task(self.operation(i, key, "import")),
            )
        return i, miss, key, move

    def output(self, replica, rid, count):
        active = self.generated[replica]
        active[rid] = active.get(rid, 0) + count

    def finish(self, replica, rid):
        total = self.generated[replica].pop(rid, 0)
        if total:
            self.lengths.append(total)

    async def ready(self, i):
        try:
            await self.moving[i][2]
        finally:
            self.moving.pop(i, None)
