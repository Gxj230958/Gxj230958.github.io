"""Build chronological Mooncake windows and reconstruct anonymous token blocks."""

from functools import lru_cache
import json
from pathlib import Path
import random

CONTEXT = 32768
BLOCK = 512


@lru_cache(maxsize=8192)
def block_tokens(block_id):
    # Two identifying tokens keep distinct trace blocks distinct at the token level.
    high, low = divmod(block_id, 32768)
    if high >= 32768:
        raise ValueError(f"trace block ID out of range: {block_id}")
    return [100 + high, 33000 + low] + random.Random(block_id).choices(
        range(100, 33000), k=BLOCK - 2
    )


def tokens(row, private=False):
    ids = [token for block in row["hash_ids"] for token in block_tokens(block)][
        : row["input_length"]
    ]
    if len(ids) != row["input_length"]:
        raise ValueError(f"incomplete trace blocks in row {row['row']}")
    if private:
        ids[0] = 70000 + row["row"]
    return ids


def window(source, family, split, index, warm=64, measured=256):
    path = Path(source) / f"{family}_trace.jsonl"
    events = [
        json.loads(line) | {"row": i}
        for i, line in enumerate(path.read_text().splitlines())
    ]
    quarter = len(events) // 4
    slices = {
        "calibrate": (0, quarter, 1),
        "validate": (quarter, 2 * quarter, 1),
        "test": (2 * quarter, len(events), 8),
    }
    a, b, count = slices[split]
    eligible = [
        r
        for r in events[a:b]
        if r["input_length"] > 0
        and r["output_length"] > 0
        and r["input_length"] + r["output_length"] <= CONTEXT
    ]
    width = warm + measured
    if not 0 <= index < count or len(eligible) < width * count:
        raise ValueError("insufficient distinct requests for the requested split")
    position = index * (len(eligible) - width) // max(1, count - 1)
    rows = eligible[position : position + width]
    return rows[:warm], rows[warm:]


def describe(source, family):
    """Ideal aligned prompt reuse, assuming infinite storage and completed predecessors."""
    events = [
        json.loads(line)
        for line in (Path(source) / f"{family}_trace.jsonl").read_text().splitlines()
    ]
    eligible = sum(
        r["output_length"] > 0
        and r["input_length"] > 0
        and r["input_length"] + r["output_length"] <= CONTEXT
        for r in events
    )
    windows = []
    for index in range(8):
        warm, rows = window(source, family, "test", index)
        done = set()
        matched = hits = 0
        for i, r in enumerate(warm + rows):
            keys = r["hash_ids"][2 : ((r["input_length"] - 1) // 1536) * 3 : 3]
            reused = 1536 * max(
                (j + 1 for j, key in enumerate(keys) if key in done), default=0
            )
            if i >= len(warm):
                matched += reused
                hits += int(reused > 0)
            done.update(r["hash_ids"][2 : (r["input_length"] // 1536) * 3 : 3])
        windows.append(
            dict(
                window=index,
                warm_first=warm[0]["row"],
                first=rows[0]["row"],
                last=rows[-1]["row"],
                arrivals_ms=[rows[0]["timestamp"], rows[-1]["timestamp"]],
                output_tokens=sum(r["output_length"] for r in rows),
                input_tokens=sum(r["input_length"] for r in rows),
                ideal_previously_seen_input_tokens=matched,
                requests_with_seen_prefix=hits,
            )
        )
    return dict(
        total=len(events),
        eligible=eligible,
        test_windows=windows,
        ideal_reused_input_fraction=sum(
            w["ideal_previously_seen_input_tokens"] for w in windows
        )
        / sum(w["input_tokens"] for w in windows),
        requests_with_seen_prefix_fraction=sum(
            w["requests_with_seen_prefix"] for w in windows
        )
        / (256 * 8),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            {
                family: describe(args.source, family)
                for family in ("conversation", "toolagent")
            },
            indent=2,
        )
    )
