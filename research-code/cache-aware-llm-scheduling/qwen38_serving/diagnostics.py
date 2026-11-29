"""Executed work, replica occupancy and repeated complete prefix blocks."""

from collections import Counter, defaultdict
import json
from traces import tokens


def batch_stats(path, rows, records, elapsed, block, encode, private):
    ids = {str(row["row"]): row for row in rows}
    placements = {r["id"]: r["replica"] for r in records}
    hashes = {}
    seen = defaultdict(set)
    busy = Counter()
    progress = Counter()
    query = replayed = conflicts = bypassed = preemptions = 0
    for line in path.read_text().splitlines():
        batch = json.loads(line)
        replica = batch.get("replica")
        if replica is None:
            replica = placements[batch["work"][0][0]]
        busy[replica] += batch["duration"]
        conflicts += batch["conflicts"]
        bypassed += batch["bypassed"]
        preemptions += batch["preemptions"]
        for rid, before, q, length, _ in batch["work"]:
            if rid not in ids:
                raise ValueError(f"unexpected measured request {rid}")
            query += q
            replayed += max(0, min(q, progress[rid] - before))
            progress[rid] = max(progress[rid], before + q)
            end = min(before + q, length - 1) // block
            for k in range((before + block - 1) // block, end):
                if rid not in hashes:
                    row = ids[rid]
                    prompt = (
                        row["prompt_token_ids"]
                        if "prompt_token_ids" in row
                        else tokens(row, private)
                    )
                    hashes[rid] = encode(prompt, block)
                seen[hashes[rid][k]].add(replica)
    return dict(
        executed_tokens=query,
        replayed_tokens=replayed,
        preemptions=preemptions,
        state_conflicts=conflicts,
        bypassed=bypassed,
        cross_replica_duplicate_prefix_tokens=block
        * sum(len(v) - 1 for v in seen.values()),
        busy_fraction={r: seconds / elapsed for r, seconds in busy.items()},
    )
