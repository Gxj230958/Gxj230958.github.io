"""Per-replica prefix state and arrivals outstanding at the streaming client."""

import json
import time
from pathlib import Path


def prefill_time(size, cached, decodes, cost):
    q = size - cached
    pairs = q * (cached + (q + 1) / 2)
    return (
        cost["prefill_s"] * q
        + cost.get("pair_s", 0.0) * pairs
        + cost["mixed_s"] * decodes * q / cost["block"]
    )


class Replica:
    def __init__(self, url, directory):
        self.url = url
        self.directory = Path(directory)
        self.pending = {}
        self.decoding = set()
        self.producers = {}
        self.mtime = None
        self.full = set()
        self.recurrent = set()

    def matches(self, hashes):
        path = self.directory / "prefix.json"
        if not path.exists():
            self.mtime = None
            self.full.clear()
            self.recurrent.clear()
            return 0
        mtime = path.stat().st_mtime_ns
        if self.mtime != mtime:
            data = json.loads(path.read_bytes())
            self.full = set(data["full"])
            self.recurrent = set(data["recurrent"])
            self.mtime = mtime
        matched = 0
        for i, h in enumerate(hashes, 1):
            if h not in self.full:
                break
            if h in self.recurrent:
                matched = i
        return matched

    @property
    def load(self):
        return len(self.pending) + len(self.decoding)

    @property
    def pending_seconds(self):
        return sum(work for _, _, work in self.producers.values())

    def reserve(self, rid, hashes, size, uncached, cost):
        work = cost["launch_s"] + prefill_time(
            size, size - uncached, len(self.decoding), cost
        )
        ready = time.monotonic() + self.pending_seconds + work
        self.producers[rid] = (hashes, ready, work)
        self.pending[rid] = uncached

    def projected_prefixes(self, hashes):
        for producer, ready, _ in self.producers.values():
            matched = 0
            for a, b in zip(producer, hashes):
                if a != b:
                    break
                matched += 1
            if matched:
                yield matched, ready

    def begin_decode(self, rid):
        self.producers.pop(rid, None)
        self.pending.pop(rid, None)
        self.decoding.add(rid)

    def finish(self, rid):
        self.producers.pop(rid, None)
        self.pending.pop(rid, None)
        self.decoding.discard(rid)


def select(replicas, hashes, size, policy, cost):
    block = cost["block"]
    candidates = []
    minload = min(r.load for r in replicas)
    for i, rep in enumerate(replicas):
        hit = block * rep.matches(hashes)
        uncached = size - hit
        queued = sum(rep.pending.values())
        if policy == "shortest":
            rank = (rep.load, queued)
        elif policy == "affinity":
            # Bounded longest prefix preference, then least outstanding work.
            overloaded = rep.load - minload > cost["affinity_slack"]
            rank = (overloaded, -hit if not overloaded else 0, rep.load, queued)
        elif policy == "cost":
            d = len(rep.decoding)
            queue_time = rep.pending_seconds + cost["decode_s"] * d
            delay = queue_time + prefill_time(size, hit, d, cost)
            now = time.monotonic()
            for blocks, ready in rep.projected_prefixes(hashes):
                if blocks * block > hit:
                    delayed = (
                        max(queue_time, ready - now)
                        + cost["launch_s"]
                        + prefill_time(size, blocks * block, d, cost)
                    )
                    delay = min(delay, delayed)
            rank = (delay, rep.load)
        else:
            raise ValueError(policy)
        candidates.append((rank, i, uncached))
    _, i, uncached = min(candidates)
    return i, uncached
