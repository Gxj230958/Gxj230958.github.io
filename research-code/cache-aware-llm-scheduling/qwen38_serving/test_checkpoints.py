import asyncio
from types import SimpleNamespace
from checkpoint_report import transfer_rows
from placement import Placement, warm_candidates
from router import Replica


def test_hot_prefix_and_private_trace():
    rows = [dict(row=i, hash_ids=[3, i + 10], input_length=800) for i in range(4)]
    assert len(warm_candidates(rows, False, (512,), 1)[0]) == 512
    assert not warm_candidates(rows, True, (512,), 1)


def test_placement_charges_import_and_excludes_occupied_destinations(tmp_path):
    reps = [Replica(str(i), tmp_path) for i in range(2)]
    placement = Placement(SimpleNamespace(replicas=reps), "dynamic", tmp_path)
    prefix = [4] * 512
    placement.entries["a"] = dict(ids=prefix, count=512)
    placement.resident[0] = "a"
    costs = dict(block=1536, decode_s=0.02, prefill_s=0.001, launch_s=0.01, mixed_s=0)

    async def run():
        assert (await placement.choose(prefix + [8], [], "cost", costs))[0] == 0
        reps[0].reserve("busy", [], 10000, 10000, costs)
        placement.import_time = {512: 10}
        assert (await placement.choose(prefix + [8], [], "cost", costs))[2:] == (
            None,
            False,
        )
        placement.import_time = {512: 0.02}

        async def operation(index, key, op):
            placement.resident[index] = key

        placement.operation = operation
        i, uncached, key, move = await placement.choose(prefix + [8], [], "cost", costs)
        assert (i, uncached, key, move) == (1, 1, "a", True)
        reps[i].reserve("first", [], 513, 1, costs)
        assert (await placement.choose(prefix + [9], [], "cost", costs)) == (
            1,
            1,
            "a",
            False,
        )
        await placement.ready(i)
        reps[i].finish("first")
        placement.resident[1] = None
        reps[1].decoding.add("reading")
        assert not (await placement.choose(prefix + [8], [], "cost", costs))[-1]

    asyncio.run(run())


def test_transfer_statistics_pair_copy_and_latency_before_taking_median():
    rows = [
        dict(
            length=512,
            bytes=100,
            cold_ttft_s=1,
            export_s=0.1,
            import_s=i,
            restored_ttft_s=r,
        )
        for i, r in [(1, 8), (8, 1), (3, 3)]
    ]
    assert transfer_rows(rows)[0]["staged"] == 9
