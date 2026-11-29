"""Own the lifetime of a set of local, health-checked TP2 workers."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import signal
import sys
import socket
from idle import require_idle

import aiohttp


@asynccontextmanager
async def cluster(args):
    root = Path(__file__).resolve().parent
    cpus = sorted(os.sched_getaffinity(0))
    count = len(args.pairs)
    width = min(8, len(cpus) // count)
    if not width:
        raise RuntimeError("insufficient host CPUs for these replicas")
    cards = [int(v) for pair in args.pairs for v in pair.split(",")]
    if len(cards) != 2 * count or len(set(cards)) != len(cards):
        raise ValueError("each TP2 worker requires a disjoint device pair")
    health = await asyncio.create_subprocess_exec(
        "bash",
        "-c",
        "source /usr/local/Ascend/cann/set_env.sh && npu-smi info",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    raw, _ = await health.communicate()
    status = raw.decode()
    (args.output / "devices.txt").write_text(status)
    if health.returncode:
        raise RuntimeError("NPU status query failed; see devices.txt")
    require_idle(status, cards)
    logs, children, urls = [], [], []
    try:
        for i, pair in enumerate(args.pairs):
            directory = args.output.resolve() / f"worker-{i}"
            directory.mkdir()
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            log = (directory / "engine.log").open("w")
            logs.append(log)
            env = os.environ | dict(
                STUDY_CODE=str(root),
                STUDY_PYTHON=sys.executable,
                STUDY_CPUS=",".join(map(str, cpus[i * width : (i + 1) * width])),
            )
            if getattr(args, "graph", False):
                env["VLLM_CACHE_ROOT"] = str(directory / "compile-cache")
            child = await asyncio.create_subprocess_exec(
                "bash",
                str(root / "replica.sh"),
                pair,
                str(root / "server.py"),
                args.model,
                str(directory),
                "--port",
                str(port),
                "--seqs",
                str(args.seqs),
                *(["--graph"] if getattr(args, "graph", False) else []),
                *(["--checkpoints"] if getattr(args, "checkpoints", False) else []),
                stdout=log,
                stderr=log,
                start_new_session=True,
                env=env,
            )
            children.append(child)
            urls.append(f"http://127.0.0.1:{port}")
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=2)
        ) as session:
            waiting = set(urls)
            while waiting:
                for child, url in zip(children, urls):
                    if child.returncode is not None:
                        raise RuntimeError(
                            f"worker {url} exited with {child.returncode}; see engine.log"
                        )
                    if url in waiting:
                        try:
                            async with session.get(url + "/health") as response:
                                if response.status == 200:
                                    waiting.remove(url)
                        except (aiohttp.ClientError, asyncio.TimeoutError):
                            pass
                if waiting:
                    await asyncio.sleep(1)
        yield urls
    finally:
        for child in children:
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGTERM)
        await asyncio.gather(*(child.wait() for child in children))
        for log in logs:
            log.close()
