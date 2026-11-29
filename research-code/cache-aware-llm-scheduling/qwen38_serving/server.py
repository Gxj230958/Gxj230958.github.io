"""Local streaming benchmark endpoint for one TP2 replica."""

import argparse
import json
from pathlib import Path

from aiohttp import web
from runtime import control, engine_args, seed_costs


async def create(app):
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    args = app["args"]
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    control(directory, "fcfs", "startup.jsonl", [8] * 6)
    config = engine_args(args.model, directory, seed_costs(), args.seqs, args.budget)
    if args.graph:
        config["worker_cls"] = "hot_worker.TextWorker"
        config["enforce_eager"] = False
        config["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
    if args.checkpoints:
        config.update(
            worker_cls="hot_worker.CheckpointWorker",
            scheduler_cls="hot_scheduler.CheckpointScheduler",
        )
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**config))
    active = set()

    resident = {}
    readers = set()
    moving = False

    async def checkpoint(request):
        nonlocal moving
        body = await request.json()
        if moving or (readers if body["op"] == "import" else active):
            raise web.HTTPConflict(text="checkpoint is in use")
        moving = True
        try:
            op = body["op"]
            if op == "timings":
                return web.json_response(
                    await engine.collective_rpc("checkpoint_io", args=(op,))
                )
            key = body["key"]
            ids = body["ids"]
            length = len(ids)
            if length not in (512, 1536, 3072, 6144):
                raise web.HTTPBadRequest(text="unsupported checkpoint length")
            if op == "capture":
                rid = "checkpoint-seed"
                params = SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    ignore_eos=True,
                    detokenize=False,
                    extra_args=dict(
                        capture_checkpoint=key, logical_request_id=rid, fair_user="warm"
                    ),
                )
                async for _ in engine.generate({"prompt_token_ids": ids}, params, rid):
                    pass
                ranks = await engine.collective_rpc("checkpoint_io", args=("status",))
                if any(tuple(r["key"] or ()) != (key, length) for r in ranks):
                    raise RuntimeError("incomplete TP checkpoint")
            elif op in ("import", "export"):
                if op == "export" and resident.get(key) != ids:
                    raise web.HTTPConflict(text="checkpoint is no longer resident")
                ranks = await engine.collective_rpc(
                    "checkpoint_io",
                    args=(op, body["directory"], key, length, body.get("sizes")),
                )
            else:
                raise web.HTTPBadRequest(text="unknown checkpoint operation")
            resident.clear()
            resident[key] = ids
            return web.json_response(ranks)
        finally:
            moving = False

    if args.checkpoints:
        app.router.add_post("/checkpoint", checkpoint)

    async def reset(request):
        body = await request.json()
        if active or moving:
            raise web.HTTPConflict(text="replica still has active requests")
        if not await engine.reset_prefix_cache():
            raise web.HTTPConflict(text="cache reset failed")
        if args.checkpoints:
            await engine.collective_rpc("checkpoint_io", args=("clear",))
            resident.clear()
        (directory / "prefix.json").unlink(missing_ok=True)
        control(
            directory,
            body["mode"],
            body["log"],
            body["mixed_blocks"],
            accounting=body.get("accounting"),
            **body.get("limits", {}),
        )
        return web.json_response(True)

    async def generate(request):
        body = await request.json()
        rid = body["id"]
        if moving:
            raise web.HTTPConflict(text="checkpoint transfer pending")
        key = body.get("checkpoint_key")
        extra = {}
        if key is not None:
            prefix = resident.get(key)
            if not prefix or body["ids"][: len(prefix)] != prefix:
                raise web.HTTPConflict(text="prefix mismatch")
            extra = dict(checkpoint_key=key, checkpoint_tokens=len(prefix))
        params = SamplingParams(
            temperature=0.0,
            ignore_eos=True,
            detokenize=False,
            max_tokens=body["limit"],
            output_kind=RequestOutputKind.DELTA,
            extra_args=dict(
                logical_request_id=rid, fair_user=body.get("tenant", "trace"), **extra
            ),
        )
        stream = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        active.add(rid)
        if key is not None:
            readers.add(rid)
        try:
            await stream.prepare(request)
            async for out in engine.generate(
                {"prompt_token_ids": body["ids"]}, params, rid
            ):
                ids = list(out.outputs[0].token_ids) if out.outputs else []
                if ids:
                    await stream.write(
                        (json.dumps([ids, out.num_cached_tokens]) + "\n").encode()
                    )
            readers.discard(rid)
            active.discard(rid)
            await stream.write_eof()
        finally:
            readers.discard(rid)
            active.discard(rid)
        return stream

    app.router.add_post("/generate", generate)
    app.router.add_post("/trial", reset)

    async def health(request):
        return web.json_response(
            {
                "directory": str(directory.resolve()),
                "seqs": args.seqs,
                "budget": args.budget,
            }
        )

    app.router.add_get("/health", health)
    yield
    engine.shutdown()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("directory", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--seqs", type=int, default=8)
    p.add_argument("--budget", type=int, default=12288)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--checkpoints", action="store_true")
    args = p.parse_args()
    app = web.Application()
    app["args"] = args
    app.cleanup_ctx.append(create)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
