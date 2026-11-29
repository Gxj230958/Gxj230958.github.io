import json
import numpy as np
from diagnostics import batch_stats
from fit import fit
from report import METRICS, summarize
from router import Replica, select
from traces import tokens, window


def test_hybrid_prefix_requires_contiguous_attention_and_terminal_state(tmp_path):
    r = Replica("local", tmp_path)
    (tmp_path / "prefix.json").write_text(
        json.dumps(dict(full=["a", "b", "d"], recurrent=["b", "d"]))
    )
    assert r.matches(["a"]) == 0
    assert r.matches(["a", "b", "c", "d"]) == 2
    (tmp_path / "prefix.json").unlink()
    assert r.matches(["a", "b"]) == 0


def test_arrival_reservation_changes_route_before_first_token(tmp_path):
    replicas = [Replica(str(i), tmp_path / str(i)) for i in range(2)]
    costs = dict(
        block=1536,
        prefill_s=0.001,
        decode_s=0.015,
        launch_s=0.05,
        mixed_s=0.002,
        affinity_slack=2,
    )
    i, n = select(replicas, [], 2000, "cost", costs)
    replicas[i].reserve("a", [], 2000, n, costs)
    assert select(replicas, [], 2000, "cost", costs)[0] != i
    replicas[i].begin_decode("a")
    assert replicas[i].load == 1 and not replicas[i].pending
    replicas[i].finish("a")
    assert replicas[i].load == 0


def test_trace_windows_are_disjoint_and_private_prompts_keep_lengths(tmp_path):
    rows = [
        dict(
            timestamp=i * 101, input_length=1537, output_length=7, hash_ids=[1, 2, 3, 4]
        )
        for i in range(180)
    ]
    (tmp_path / "conversation_trace.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    base = set()
    for split, n in [("calibrate", 1), ("validate", 1), ("test", 8)]:
        for i in range(n):
            warm, timed = window(tmp_path, "conversation", split, i, 2, 6)
            ids = {r["row"] for r in warm + timed}
            assert len(ids) == 8 and not ids & base
            base.update(ids)
            assert tokens(timed[0]) == tokens(timed[1])
            assert len(tokens(timed[0], True)) == 1537
            assert tokens(timed[0], True)[0] != tokens(timed[1], True)[0]


def test_real_batch_cost(tmp_path):
    x = []
    for i, (p, d) in enumerate(
        [(1536, 0), (1536, 1), (3072, 2), (0, 4), (0, 8), (1536, 4)]
    ):
        work = ([["a", 0, p, 3073, 0]] if p else []) + [
            ["b", 4000 + j, 1, 4000, 0] for j in range(d)
        ]
        x.append(
            dict(
                work=work,
                duration=0.05 + 0.0001 * p + 0.0008 * d + 0.0003 * p * d / 1536,
            )
        )
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(v) + "\n" for v in x))
    c = fit([tmp_path])
    assert np.allclose(
        [c["launch_s"], c["prefill_s"], c["decode_s"], c["mixed_s"]],
        [0.05, 0.0001, 0.0008, 0.0003],
    )


def test_gate_uses_both_families_both_loads_and_requires_eight_replicas(tmp_path):
    (tmp_path / "frozen.json").write_text(
        json.dumps(dict(replicas=8, winner="fcfs-affinity"))
    )
    for f in ("conversation", "toolagent"):
        for w in range(8):
            for load in ("normal", "backlog"):
                for r in (0, 1):
                    for mode in ("baseline", "local", "routing", "joint"):
                        path = (
                            tmp_path / "held-out" / f / f"w{w}" / load / f"r{r}" / mode
                        )
                        path.mkdir(parents=True)
                        q = {k: 100 for k in METRICS}
                        if mode != "baseline":
                            q["output_tokens_s"] = 112
                        if mode == "joint" and f == "conversation" and load == "normal":
                            q["p95_itl_s"] = 106
                        (path / "metrics.json").write_text(
                            json.dumps(
                                q
                                | dict(
                                    requests=256, output_tokens=1800, merged_frames=0
                                )
                            )
                        )
    result = summarize(tmp_path)
    assert not result["accepted"]
    assert (
        abs(result["effects"]["joint"]["backlog"]["output_tokens_s"]["change"] - 12)
        < 1e-8
    )


def test_duplicate_prefix_is_counted_across_replicas_only(tmp_path):
    rows = [dict(row=i, prompt_token_ids=[1] * 1537) for i in range(3)]
    records = [dict(id=str(i), replica=int(i == 2)) for i in range(3)]
    steps = [
        dict(
            duration=0.2,
            replica=int(i == 2),
            work=[[str(i), 0, 1536, 1537, 0]],
            conflicts=0,
            bypassed=0,
            preemptions=0,
        )
        for i in range(3)
    ]
    p = tmp_path / "steps.jsonl"
    p.write_text("".join(json.dumps(s) + "\n" for s in steps))
    data = batch_stats(
        p, rows, records, 2.0, 1536, lambda ids, block: ["prefix"], False
    )
    assert data["cross_replica_duplicate_prefix_tokens"] == 1536
    assert data["executed_tokens"] == 3 * 1536
    assert data["busy_fraction"] == {0: 0.2, 1: 0.1}


def test_future_prefix_is_never_returned_as_a_ready_hit(tmp_path):
    rep = Replica("local", tmp_path)
    cost = dict(
        block=1536,
        prefill_s=0.001,
        decode_s=0.01,
        launch_s=0.03,
        mixed_s=0.001,
        affinity_slack=1,
    )
    rep.reserve("producer", ["a", "b"], 3100, 3100, cost)
    assert next(rep.projected_prefixes(["a", "b", "c"]))[0] == 2
    assert select([rep], ["a", "b"], 3073, "cost", cost) == (0, 3073)
    rep.begin_decode("producer")
    assert list(rep.projected_prefixes(["a"])) == []


def test_infeasible_one_block_does_not_force_a_long_stall_every_step(tmp_path):
    rows = []
    for prefills, decodes in [(0, 1), (0, 2), (0, 4), (0, 8)] * 25 + [
        (1536, 0),
        (1536, 1),
        (3072, 2),
        (1536, 4),
    ]:
        work = [["p", 0, prefills, 3200, 0]] if prefills else []
        work += [[str(i), 4000, 1, 4000, 0] for i in range(decodes)]
        rows.append(
            dict(
                work=work,
                duration=0.065
                + 0.0002 * prefills
                + 0.001 * decodes
                + 0.01 * prefills * decodes / 1536,
            )
        )
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows))
    assert fit([tmp_path])["mixed_blocks"] == [None] * 6


def test_same_uncached_suffix_costs_more_against_a_longer_context():
    from router import prefill_time

    cost = dict(prefill_s=0.0002, pair_s=2.0e-9, mixed_s=0.0, block=1536)
    short = prefill_time(1536, 0, 0, cost)
    cached = prefill_time(4608, 3072, 0, cost)
    assert np.isclose(cached - short, 1536 * 3072 * cost["pair_s"])
