"""Compare greedy outputs and observed initial prefix hits on each replica."""

import asyncio
import json
from pathlib import Path
from tokenizers import Tokenizer
from runtime import BLOCK


def prompts(model):
    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    sentence = encode(
        "The observatory in Edinburgh tracked the positions of five stars each night. "
    )
    prefix = (sentence * (BLOCK // len(sentence) + 1))[:BLOCK]
    return [
        prefix + encode("\nWhich city is mentioned? Answer:"),
        prefix + encode("\nHow many stars were tracked? Answer:"),
        encode("In one word, what is the capital of France? The answer is"),
    ]


async def verify_replicas(live, model):
    ids = prompts(model)[0]

    async def check_one(index, rep):
        async with live.session.post(
            rep.url + "/trial",
            json=dict(mode="fcfs", log="correctness.jsonl", mixed_blocks=[8] * 6),
        ) as resp:
            resp.raise_for_status()
        hashes = live.encode(ids, BLOCK)
        matched = []
        generated = []
        for i in range(2):
            predicted = rep.matches(hashes) * BLOCK
            values = []
            initial = None
            sizes = []
            async with live.session.post(
                rep.url + "/generate",
                json=dict(id=f"check-{index}-{i}", ids=ids, limit=6),
            ) as resp:
                resp.raise_for_status()
                async for line in resp.content:
                    tokens, hit = json.loads(line)
                    if initial is None:
                        initial = hit
                    values.extend(tokens)
                    sizes.append(len(tokens))
            if (
                initial != predicted
                or initial != i * BLOCK
                or len(values) != 6
                or any(s != 1 for s in sizes)
            ):
                raise ValueError(
                    f"prefix or streaming mismatch at replica {index}: {initial}, {predicted}, {sizes}"
                )
            matched.append(initial)
            generated.append(values)
        return dict(replica=index, initial_hits=matched, outputs=generated)

    results = await asyncio.gather(
        *(check_one(i, rep) for i, rep in enumerate(live.replicas))
    )
    expected = results[0]["outputs"][0]
    if any(ids != expected for r in results for ids in r["outputs"]):
        raise ValueError(
            "greedy token mismatch between cold, warm or replica executions"
        )
    return results
