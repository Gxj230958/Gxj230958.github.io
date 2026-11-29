"""Summarize paired windows and export the throughput–latency ablation figure."""

import argparse
import json
from pathlib import Path

import numpy as np

FAMILIES = ("conversation", "toolagent")
METRICS = ("output_tokens_s", "p95_ttft_s", "p95_itl_s")


def measured(path):
    return json.loads((path / "metrics.json").read_text())


def summarize(root, methods=None, held_out=None, metadata=None):
    held_out = held_out or root / "held-out"
    metadata = metadata or json.loads((root / "frozen.json").read_text())
    methods = methods or (["local"] if metadata["replicas"] == 1 else ["local", "routing", "joint"])
    rng = np.random.default_rng(8349)
    # Repeats share a workload window. Each bootstrap draw resamples whole paired windows.
    indices = rng.integers(8, size=(10000, len(FAMILIES), 8))
    summary = {}
    for method in methods:
        summary[method] = {}
        for load in ("normal", "backlog"):
            deltas = np.empty((len(FAMILIES), 8, len(METRICS)))
            for f, family in enumerate(FAMILIES):
                for w in range(8):
                    changes = []
                    for repeat in (0, 1):
                        d = held_out / family / f"w{w}" / load / f"r{repeat}"
                        a, b = measured(d / "baseline"), measured(d / method)
                        if (
                            a["requests"] != 256
                            or b["requests"] != 256
                            or a["output_tokens"] != b["output_tokens"]
                        ):
                            raise ValueError(f"work differs in {d}")
                        if a["merged_frames"] or b["merged_frames"]:
                            raise ValueError(
                                f"cannot certify individual token latency in {d}"
                            )
                        changes.append([100 * (b[k] / a[k] - 1) for k in METRICS])
                    deltas[f, w] = np.mean(changes, axis=0)
            boot = deltas[np.arange(len(FAMILIES))[None, :, None], indices].mean(
                axis=(1, 2)
            )
            summary[method][load] = {
                k: dict(
                    change=float(deltas[:, :, j].mean()),
                    interval=np.percentile(boot[:, j], [2.5, 97.5]).tolist(),
                    by_family=dict(
                        zip(FAMILIES, deltas[:, :, j].mean(axis=1).tolist())
                    ),
                )
                for j, k in enumerate(METRICS)
            }
    primary = summary[methods[-1]]
    gain = primary["backlog"][METRICS[0]]
    passed = (
        metadata["replicas"] == 8
        and gain["change"] >= 10
        and gain["interval"][0] > 0
        and min(gain["by_family"].values()) > 0
        and all(
            max(primary[load][m]["by_family"].values()) <= 5
            for load in primary
            for m in METRICS[1:]
        )
    )
    return dict(
        replicas=metadata["replicas"],
        baseline=metadata["winner"],
        effects=summary,
        accepted=passed,
    )


def figure(data, root, pilot=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(8.2, 2.6), sharey=True, layout="constrained"
    )
    names = {"local": "Local only", "routing": "Routing only", "joint": "Combined"}
    colors = {"local": "#765540", "routing": "#A45320", "joint": "#286345"}
    for ax, key, title in zip(
        axes,
        METRICS,
        ("Output throughput", "P95 time to first token", "P95 inter-token latency"),
    ):
        ax.axvline(0, ls=":", lw=0.9, color="#777777")
        for y, (method, groups) in enumerate(data["effects"].items()):
            rec = groups["backlog"][key]
            low, high = rec.get("interval", [rec["change"]] * 2)
            ax.plot([low, high], [y, y], color=colors[method], lw=1.5)
            ax.scatter(rec["change"], y, s=33, color=colors[method])
        ax.set_yticks(range(len(data["effects"])), [names[k] for k in data["effects"]])
        ax.set_ylim(len(data["effects"]) - 0.45, -0.55)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(
            "Higher is better (%)" if key == METRICS[0] else "Lower is better (%)"
        )
        ax.tick_params(axis="y", labelleft=ax is axes[0], left=ax is axes[0])
    fig.suptitle(
        f"{data['family']} · two TP2 replicas · change from FCFS + prefix affinity"
        if pilot
        else f"Qwen3.8-27B · {data['replicas']} TP2 replicas · high load"
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / f"ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.pilot:
        base = measured(a.root / "fcfs-affinity")
        effects = {}
        for label, slug in [
            ("local", "hybrid-affinity"),
            ("routing", "fcfs-cost"),
            ("joint", "hybrid-cost"),
        ]:
            row = measured(a.root / slug)
            if base["output_tokens"] != row["output_tokens"]:
                raise ValueError("unequal work")
            if any(x["p95_itl_s"] is None for x in (base, row)):
                raise ValueError("unresolved token delivery times")
            effects[label] = {
                "backlog": {
                    k: {"change": 100 * (row[k] / base[k] - 1)} for k in METRICS
                }
            }
        data = dict(
            replicas=base["replicas"],
            family={"conversation": "Conversation", "toolagent": "Tool & Agent"}[
                json.loads((a.root / "experiment.json").read_text())["family"]
            ],
            effects=effects,
            design="all arrivals released together, one calibration window",
        )
    else:
        data = summarize(a.root)
    (a.root / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    figure(data, a.root, a.pilot)


if __name__ == "__main__":
    main()
