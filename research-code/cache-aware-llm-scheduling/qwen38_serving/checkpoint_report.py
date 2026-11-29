"""Summarize completed crossover experiments and paired, fixed-window serving results."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def census(source):
    from collections import Counter
    from traces import window

    result = {}
    for family in ("conversation", "toolagent"):
        counts = Counter()
        for w in range(8):
            warm, rows = window(source, family, "test", w)
            heads = Counter(r["hash_ids"][0] for r in warm if r["input_length"] >= 512)
            head = heads.most_common(1)[0][0]
            seen = set()
            for i, r in enumerate(warm + rows):
                keys = [
                    tuple(r["hash_ids"][:j])
                    for j in range(1, r["input_length"] // 512 + 1)
                ]
                longest = max(
                    (
                        j
                        for j, k in enumerate(keys[: (r["input_length"] - 1) // 512], 1)
                        if k in seen
                    ),
                    default=0,
                )
                if i >= len(warm):
                    hot = r["input_length"] > 512 and r["hash_ids"][0] == head
                    native = longest // 3 * 1536
                    counts.update(
                        dict(
                            requests=1,
                            input_tokens=r["input_length"],
                            ideal_512=longest * 512,
                            ideal_1536=native,
                            warm_head_hits=int(hot),
                            static_extra_tokens=512 * int(hot and native == 0),
                        )
                    )
                seen.update(keys)
        result[family] = dict(counts)
    return result


def transfer_rows(records):
    groups = {}
    for r in records:
        groups.setdefault(r["length"], []).append(r)
    result = []
    for length, rows in sorted(groups.items()):
        measurements = {
            "cold": [r["cold_ttft_s"] for r in rows],
            "resident": [r["restored_ttft_s"] for r in rows],
            "staged": [r["import_s"] + r["restored_ttft_s"] for r in rows],
            "fresh": [
                r["export_s"] + r["import_s"] + r["restored_ttft_s"] for r in rows
            ],
        }
        seed = (
            median(r["capture_s"] + r["export_s"] for r in rows)
            if all("capture_s" in r for r in rows)
            else None
        )
        saved = median(
            r["cold_ttft_s"] - r["import_s"] - r["restored_ttft_s"] for r in rows
        )
        result.append(
            dict(
                length=length,
                bytes=rows[0]["bytes"],
                trials=len(rows),
                seed_and_export_s=seed,
                saved_per_cold_destination_s=saved,
                cold_destinations_to_pay_for_seed=math.floor(seed / saved) + 1
                if seed is not None and saved > 0
                else None,
                **{k: median(v) for k, v in measurements.items()},
                **{k + "_min": min(v) for k, v in measurements.items()},
                **{k + "_max": max(v) for k, v in measurements.items()},
            )
        )
    return result


def figure(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.5, 3.3), layout="constrained")
    x = [r["length"] for r in rows]
    for key, label, marker, color in (
        ("cold", "Recompute", "o", "#333532"),
        ("fresh", "Export + import + resume", "s", "#9c442a"),
        ("staged", "Import + resume", "^", "#5d732d"),
        ("resident", "Resident resume", "D", "#ad822b"),
    ):
        y = [1000 * r[key] for r in rows]
        low = [1000 * (r[key] - r[key + "_min"]) for r in rows]
        high = [1000 * (r[key + "_max"] - r[key]) for r in rows]
        ax.errorbar(
            x,
            y,
            yerr=[low, high],
            marker=marker,
            label=label,
            color=color,
            capsize=2,
            elinewidth=0.7,
        )
    ax.set(
        xlabel="Reusable prefix (tokens)",
        ylabel="Time to first token (ms)",
        xticks=x,
        ylim=(0, None),
    )
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    fig.savefig(out / "checkpoint-crossover.pdf")
    fig.savefig(out / "checkpoint-crossover.png", dpi=240)
    plt.close(fig)


def serving(root):
    results = []
    for p in sorted(root.glob("*/w*/*/r*/*/metrics.json")):
        metrics = json.loads(p.read_text())
        family, w, load, repeat, arm, _ = p.relative_to(root).parts
        requests = json.loads((p.parent / "requests.json").read_text())
        end_by_replica = {}
        for r in requests:
            i = r["replica"]
            end_by_replica[i] = max(end_by_replica.get(i, 0.0), r["token_times_s"][-1])
        ends = sorted(end_by_replica.values())
        last = max(requests, key=lambda r: r["token_times_s"][-1])
        last_arrival = max(r["arrival_s"] for r in requests)
        drain = ends[-1] - max(last_arrival, ends[-2] if len(ends) > 1 else 0)

        results.append(
            dict(
                family=family,
                window=w,
                load=load,
                repeat=repeat,
                arm=arm,
                last_replica_drain_s=drain,
                last_request_output_tokens=last["output_tokens"],
                **{
                    k: metrics.get(k)
                    for k in (
                        "requests",
                        "output_tokens",
                        "output_tokens_s",
                        "output_tokens_s_including_setup",
                        "p95_ttft_s",
                        "p95_itl_s",
                        "initial_hits",
                        "executed_tokens",
                        "merged_frames",
                        "setup_s",
                        "checkpoint_hit_tokens",
                    )
                },
            )
        )
    return results


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def screen_comparison(root, cfg):
    effects = {}
    arms = [a[0] for a in cfg["arms"] if a[0] != "baseline"]
    for family in ("conversation", "toolagent"):
        folder = root / family / "w0" / "burst"
        if not folder.exists():
            continue
        effects[family] = {}
        for arm in arms:
            pairs = []
            for repeat in range(2):
                a, b = [
                    json.loads(
                        (folder / f"r{repeat}" / name / "metrics.json").read_text()
                    )
                    for name in ("baseline", arm)
                ]
                if (
                    a["output_tokens"] != b["output_tokens"]
                    or a["requests"] != b["requests"]
                ):
                    raise ValueError(f"unequal work in {folder}")
                pair = {
                    k: 100 * (b[k] / a[k] - 1)
                    for k in ("output_tokens_s", "p95_ttft_s", "p95_itl_s")
                    if a.get(k) and b.get(k)
                }
                pair["output_tokens_s_with_setup"] = 100 * (
                    b.get("output_tokens_s_including_setup", b["output_tokens_s"])
                    / a["output_tokens_s"]
                    - 1
                )
                pair["executed_tokens_saved"] = (
                    a["executed_tokens"] - b["executed_tokens"]
                )
                pairs.append(pair)
            effects[family][arm] = dict(
                repeats=pairs,
                mean={
                    k: sum(r[k] for r in pairs) / len(pairs)
                    for k in pairs[0]
                    if all(k in r for r in pairs)
                },
            )
    return effects


def warm_cohorts(root, source, nrep):
    from collections import defaultdict
    from placement import warm_candidates
    from traces import tokens, window

    result = {}
    for family in ("conversation", "toolagent"):
        family_dir = root / family / "w0" / "burst"
        if not family_dir.exists():
            continue
        warm, rows = window(source, family, "validate", 0, warm=8, measured=32)
        candidates = warm_candidates(warm, False, (512, 1536, 3072, 6144), nrep)
        cohorts = {}
        for row in rows:
            ids = tokens(row)
            cohorts[str(row["row"])] = max(
                (len(k) for k in candidates if tuple(ids[: len(k)]) == k), default=0
            )
        samples = defaultdict(lambda: defaultdict(list))
        for repeat in range(2):
            path = family_dir / f"r{repeat}"

            def requests(arm):
                return {
                    x["id"]: x
                    for x in json.loads((path / arm / "requests.json").read_text())
                }

            base = requests("baseline")
            exp = requests("combined")
            for rid, n in cohorts.items():
                a, b = base[rid], exp[rid]
                samples[n][rid].append(
                    (b["token_times_s"][0] - b["arrival_s"])
                    - (a["token_times_s"][0] - a["arrival_s"])
                )
        result[family] = {
            n: dict(
                requests=len(v),
                median_paired_ttft_change_s=median(
                    sum(rep) / len(rep) for rep in v.values()
                ),
            )
            for n, v in samples.items()
        }
    return result


def screen_figure(effects, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=(8.4, 2.9), layout="constrained", sharey=True
    )
    families = [("conversation", "Conversation"), ("toolagent", "Tool & Agent")]
    palette = {"static": "#916826", "combined": "#45653d"}
    for ax, metric, title in zip(
        axes,
        ("output_tokens_s", "p95_ttft_s", "p95_itl_s"),
        ("Output throughput", "P95 first token", "P95 token interval"),
    ):
        ax.axvline(0, color=".6", lw=0.8)
        for y, (family, _) in enumerate(families):
            for arm, offset in (("static", -0.13), ("combined", 0.13)):
                if arm not in effects.get(family, {}):
                    continue
                rows = effects[family][arm]["repeats"]
                xs = [r[metric] for r in rows if metric in r]
                if not xs:
                    continue
                ax.plot(xs, [y + offset] * len(xs), color=palette[arm], lw=1.3)
                ax.scatter(
                    xs,
                    [y + offset] * len(xs),
                    s=30,
                    facecolor="white",
                    edgecolor=palette[arm],
                    zorder=3,
                )
                ax.scatter(
                    [sum(xs) / len(xs)],
                    [y + offset],
                    color=palette[arm],
                    s=16,
                    zorder=4,
                )
        ax.set(
            title=title,
            xlabel="Change from native (%)",
            yticks=[0, 1],
            yticklabels=[f[1] for f in families],
            ylim=(-0.45, 1.45),
        )
        ax.grid(axis="x", alpha=0.15)
    handles = [
        plt.Line2D([0], [0], color=color, marker="o", label=label)
        for color, label in [
            ("#916826", "Static replication"),
            ("#45653d", "Dynamic placement"),
        ]
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(out / "screen-effects.pdf")
    fig.savefig(out / "screen-effects.png", dpi=240)
    plt.close(fig)


def paired(root):
    from report import summarize

    cfg = json.loads((root / "configuration.json").read_text())
    return summarize(
        root,
        methods=[
            arm[0] for arm in cfg["arms"] if arm[0] not in ("baseline", "combined")
        ]
        + ["combined"],
        held_out=root,
        metadata=cfg["frozen"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trace-source", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trace_source:
        (args.output / "checkpoint-census.json").write_text(
            json.dumps(census(args.trace_source), indent=2) + "\n"
        )
    rows = transfer_rows(json.loads((args.root / "transfer.json").read_text()))
    write_csv(args.output / "checkpoint-transfer.csv", rows)
    write_csv(args.output / "checkpoint-serving.csv", serving(args.root))
    figure(rows, args.output)
    cfg = args.root / "configuration.json"
    if cfg.is_file() and json.loads(cfg.read_text()).get("screen"):
        effects = screen_comparison(args.root, json.loads(cfg.read_text()))
        (args.output / "screen-comparison.json").write_text(
            json.dumps(effects, indent=2) + "\n"
        )
        screen_figure(effects, args.output)
        if args.trace_source:
            cohorts = warm_cohorts(
                args.root, args.trace_source, len(json.loads(cfg.read_text())["pairs"])
            )
            (args.output / "warm-cohorts.json").write_text(
                json.dumps(cohorts, indent=2) + "\n"
            )
    if cfg.is_file() and json.loads(cfg.read_text())["frozen"]:
        (args.output / "paired.json").write_text(
            json.dumps(paired(args.root), indent=2) + "\n"
        )
