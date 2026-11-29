"""Reconstruct Qwen serving turns from the public SWE-smith tool trajectories."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path

from traces import CONTEXT


def convert(raw, tokenizer):
    tasks = {}
    for record in raw:
        row = record.get("row", record)
        task = row["instance_id"]
        if task in tasks:
            continue
        messages = json.loads(row["messages"])
        history, turns = [], []
        for msg in messages:
            clean = {"role": msg["role"], "content": msg["content"]}
            if msg.get("tool_calls"):
                clean["tool_calls"] = []
                for call in msg["tool_calls"]:
                    fn = call["function"].copy()
                    if isinstance(fn["arguments"], str):
                        fn["arguments"] = json.loads(fn["arguments"])
                    clean["tool_calls"].append({"function": fn, "type": "function"})
            if msg["role"] == "assistant":
                prefix = tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                full = tokenizer.apply_chat_template(
                    history + [clean],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                if not full.startswith(prefix):
                    raise ValueError(f"incompatible Qwen chat template for {task}")
                ids = tokenizer.encode(prefix, add_special_tokens=False)
                output = tokenizer.encode(
                    full[len(prefix) :].removesuffix("\n"), add_special_tokens=False
                )
                if output and len(ids) + len(output) <= CONTEXT:
                    turns.append(
                        dict(
                            task=task,
                            turn=len(turns),
                            prompt_token_ids=ids,
                            input_length=len(ids),
                            output_length=len(output),
                        )
                    )
            history.append(clean)
        if turns:
            tasks[task] = turns
    keys = list(tasks)
    if len(keys) < 2:
        raise ValueError(
            "two distinct SWE-smith tasks are needed for disjoint warm/test data"
        )
    result = []
    for partition, group in (
        ("warm", keys[: max(1, len(keys) // 3)]),
        ("test", keys[max(1, len(keys) // 3) :]),
    ):
        prev = {}
        for batch in zip_longest(*(tasks[k] for k in group)):
            for turn in filter(None, batch):
                idx = len(result)
                task = turn["task"]
                result.append(
                    turn
                    | dict(
                        row=idx,
                        timestamp=idx,
                        partition=partition,
                        predecessor=prev.get(task),
                    )
                )
                prev[task] = idx
    return result


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    raw = json.loads(args.input.read_text())
    rows = convert(
        raw["rows"] if isinstance(raw, dict) else raw,
        AutoTokenizer.from_pretrained(args.model, local_files_only=True),
    )
    with args.output.open("w") as out:
        for r in rows:
            out.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                split: dict(
                    tasks=len({r["task"] for r in rows if r["partition"] == split}),
                    requests=sum(r["partition"] == split for r in rows),
                )
                for split in ("warm", "test")
            }
        )
    )
