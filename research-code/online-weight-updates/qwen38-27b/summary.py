"""Recompute full-cycle throughput, matched session effects and measured capacity brackets."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
GIB = 2**30


def metrics(run, suffix=""):
    updates = [v for v in run["rounds"] if not v["warmup"]]
    rates = [r for r in run["rollouts" + suffix] if r["batches_per_update"] == 1]
    length = (
        int(suffix[1:]) if suffix else run["settings"].get("rollout_output_tokens", 128)
    )
    assert {r["version"] for r in rates} == {"base", "instruct"}
    assert all(r["cold_sentinel_match"] and r["tokens"] == 16 * length for r in rates)
    elapsed = sum(r["cycle_ms"] for r in rates)
    return {
        "pause_ms": median(r["pause_ms"] for r in updates),
        "tokens_s": sum(r["tokens"] for r in rates) * 1000 / elapsed,
        "pause_fraction": sum(r["pause_ms"] for r in rates) / elapsed,
        "generation_ms_by_batch": [r["cycle_ms"] - r["pause_ms"] for r in rates],
        "rollout_pause_ms": median(r["pause_ms"] for r in rates),
        "cycles": len(updates),
        "batches": len(rates),
        "tokens": sum(r["tokens"] for r in rates),
        "succeeding_batch_divergences": sum(r["divergent_sequences"] for r in rates),
    }


def pairs(runs, comparisons, suffix):
    paired = []
    for name, baseline_id, optimized_id in comparisons:
        baseline, optimized = runs.get(baseline_id), runs.get(optimized_id)
        if any(
            not r or r["status"] != "passed" or "rollouts" + suffix not in r
            for r in [baseline, optimized]
        ):
            continue
        assert (
            baseline["cards"] == optimized["cards"]
            and baseline["kv_tokens"] == optimized["kv_tokens"]
        )
        a, b = [metrics(r, suffix) for r in (baseline, optimized)]
        common_generation = median(
            a["generation_ms_by_batch"] + b["generation_ms_by_batch"]
        )
        ref, actual = [r["rollout_outputs" + suffix] for r in (baseline, optimized)]
        paired.append(
            {
                "pair": name,
                "runs": [baseline_id, optimized_id],
                "cards": baseline["cards"],
                "kv_tokens": baseline["kv_tokens"],
                "baseline": a,
                "optimized": b,
                "matching_sequences_in_first_batch_per_version": {
                    version: sum(
                        x == y
                        for x, y in zip(ref[version], actual[version], strict=True)
                    )
                    for version in ref
                },
                "pause_reduction_pct": 100 * (1 - b["pause_ms"] / a["pause_ms"]),
                "pause_speedup": a["pause_ms"] / b["pause_ms"],
                "throughput_gain_pct": 100 * (b["tokens_s"] / a["tokens_s"] - 1),
                "fixed_generation_estimate_pct": 100
                * (
                    (common_generation + a["rollout_pause_ms"])
                    / (common_generation + b["rollout_pause_ms"])
                    - 1
                ),
            }
        )
    if not paired:
        return None
    aggregate = {}
    for key in [
        "pause_reduction_pct",
        "pause_speedup",
        "throughput_gain_pct",
        "fixed_generation_estimate_pct",
    ]:
        values = [p[key] for p in paired]
        aggregate[key] = {"median": median(values), "range": [min(values), max(values)]}
    for mode in ["baseline", "optimized"]:
        aggregate[mode] = {
            key: median(p[mode][key] for p in paired)
            for key in ["pause_ms", "tokens_s", "pause_fraction"]
        }
    return {"pairs": paired, "aggregate": aggregate}


def main():
    runs = {}
    for file in sorted((HERE / "runs").glob("*.json")):
        run = json.loads(file.read_text())
        if isinstance(run, dict) and "settings" in run:
            runs[file.stem] = run
    output = {"performance": {}, "capacity": {}, "transport": {}, "correctness": {}}
    for tp in [2, 4]:
        comparisons = [
            (k, f"tp{tp}-broadcast-{k}", f"tp{tp}-segments-{k}") for k in "abcd"
        ]
        for suffix in ["", "_32"]:
            result = pairs(runs, comparisons, suffix)
            if result:
                output["performance"][f"tp{tp}-{suffix[1:] or 128}"] = result
    for title, comparisons in {
        "native2": [("a", "native2-unpacked", "native2-rank-segments")],
        "graph2": [
            ("a", "graph2-broadcast", "graph2-segments"),
            ("b", "graph2-broadcast-b", "graph2-segments-b"),
        ],
        "tp2-eager-broadcast-to-graph-segments": [
            ("d", "tp2-broadcast-d", "graph2-segments"),
            ("b", "combo2-eager-b", "combo2-graph-b"),
        ],
        "tp2-eager-to-graph-broadcast": [("d", "tp2-broadcast-d", "graph2-broadcast")],
    }.items():
        for suffix in ["", "_32"]:
            result = pairs(runs, comparisons, suffix)
            if result:
                output["performance"][f"{title}-{suffix[1:] or 128}"] = result
    for method in ["native", "stream"]:
        points = []
        for key, r in runs.items():
            if key.startswith("kv1-" + method + "-") and r["status"] in (
                "passed",
                "oom",
            ):
                assert r["cards"] == "14,15"
                points.append(
                    {
                        "run": key,
                        "mib": r["settings"]["kv_mib"],
                        "blocks": r.get("blocks"),
                        "tokens": r.get("kv_tokens"),
                        "phase": r["phase"],
                        "status": r["status"],
                        "updates": len(r["rounds"]),
                    }
                )
        output["capacity"][method] = sorted(points, key=lambda p: p["mib"])
    endpoints = {}
    for method in ["native", "stream"]:
        points = output["capacity"][method]
        passed = [p for p in points if p["status"] == "passed"]
        if not passed:
            continue
        top = max(passed, key=lambda p: p["mib"])
        next_block = next(
            (
                p
                for p in points
                if p["status"] == "oom" and p["blocks"] == 1 + top["blocks"]
            ),
            None,
        )
        if next_block:
            endpoints[method] = {
                "highest_passing": top,
                "success_runs": [p["run"] for p in passed if p["mib"] == top["mib"]],
                "next_block": next_block,
            }
    if len(endpoints) == 2:
        first, last = [
            endpoints[k]["highest_passing"]["tokens"] for k in ("native", "stream")
        ]
        output["capacity"]["tp1_frontier"] = dict(
            endpoints, gain_tokens=last - first, gain_percent=(last / first - 1) * 100
        )
    output["capacity"]["tp2_common_quota"] = [
        {
            "run": name,
            "mib": r["settings"]["kv_mib"],
            "tokens": r.get("kv_tokens"),
            "status": r["status"],
            "phase": r["phase"],
            "updates": len(r["rounds"]),
        }
        for name, r in runs.items()
        if name.startswith("kv2-") and r["status"] in ("oom", "passed")
    ]
    for n, r in runs.items():
        if "direct_transfer" in r:
            d = r["direct_transfer"]
            output["transport"][n] = {
                "routed_weights": len(d["routes"]),
                "per_receiver_gib": [
                    (s["direct_bytes"] + s["remainder_bytes"]) / GIB
                    for s in d["receivers"]
                ],
                "common_gib": d["receivers"][0]["remainder_bytes"] / GIB,
                "communicator_bytes": d["extra_communicator_bytes"],
            }
        if r["status"] == "passed" and r["settings"]["verify"]:
            output["correctness"][n] = {
                "updates": len(r["rounds"]),
                "cards": r["cards"],
                "version_order": [a["version"] for a in r["rounds"]],
                "probe": r.get("verification_probe"),
            }
    file = HERE / "results.json"
    file.write_text(json.dumps(output, indent=2) + "\n")
    print(file)


if __name__ == "__main__":
    main()
