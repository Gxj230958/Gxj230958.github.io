"""Render the resource and time panels from the published streaming experiment report."""

import argparse
import json
import tarfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("Eager", "Lazy", "Streaming")
INK, GOLD, RUST = "#38342e", "#97702f", "#a34b2c"
COLORS = (INK, GOLD, RUST)
PAPER, GRID = "#fcfaf6", "#d7cdbf"


def metrics(section):
    values = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("|") and len(cells) == 4:
            try:
                values[cells[0]] = np.array([float(v.replace(",", "")) for v in cells[1:]])
            except ValueError:
                continue
    return values


def panel(title):
    fig, ax = plt.subplots(figsize=(4, 2.7), facecolor=PAPER)
    fig.subplots_adjust(left=.275, right=.95, bottom=.22, top=.77)
    fig.text(.04, .9, title, fontsize=13, weight="bold", color=INK)
    ax.set_facecolor(PAPER)
    ax.set_ylim(2.46, -.46)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", width=.6, length=3, pad=4)
    return fig, ax


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.svg", metadata={"Date": None})
    fig.savefig(directory / f"{name}.pdf")
    fig.savefig(directory / f"{name}.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("archive", type=Path, help="raw-evidence.tar.gz from the same campaign")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.report.read_text()
    cpu = metrics(report.split("## Controlled CPU Comparison", 1)[1].split("## Device Method", 1)[0])
    npu = metrics(report.split("## Device Method", 1)[1].split("## Full Campaign Results", 1)[0])
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "font.size": 11, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK})
    temp = cpu["Peak owned temporary file bytes"]
    fig, ax = panel("a   Temporary files · CPU")
    ax.set(xscale="log", xlim=(1e4, 1e9), yticks=range(3), yticklabels=METHODS)
    ax.set_xticks([1e4, 1e6, 1e8], ["10 KB", "1 MB", "100 MB"])
    ax.minorticks_off()
    for i, value in enumerate(temp):
        ax.scatter(value, i, s=42, color=COLORS[i], zorder=2)
        big = value >= 1e6
        label = f"{value / 1e6:.2f} MB" if big else f"{value / 1e3:.2f} KB"
        ax.annotate(label, (value, i), xytext=(-7 if big else 7, 0), textcoords="offset points",
                    va="center", ha="right" if big else "left", color=COLORS[i], weight="bold",
                    bbox={"facecolor": PAPER, "edgecolor": "none", "pad": .8})
    fig.text(.04, .035, "Peak owned file size · logarithmic scale", fontsize=9.7)
    save(fig, args.out, "stream-temp")

    rss = npu["Peak process-tree RSS, bytes"] / 1e9
    fig, ax = panel("b   Host memory · 910B")
    ax.set(xlim=(0, 20), xticks=[0, 5, 10, 15], yticks=range(3), yticklabels=METHODS)
    ax.barh(range(3), rss, height=.30, color=COLORS, zorder=2)
    for i, value in enumerate(rss):
        ax.text(value + .45, i, f"{value:.2f}", va="center", color=COLORS[i], weight="bold")
    fig.text(.04, .035, "Peak process-tree RSS · decimal GB", fontsize=9.7)
    save(fig, args.out, "stream-rss")

    series = [cpu["First candidate call wait, s"], cpu["Total elapsed, s"], npu["Full evaluation elapsed, s"]]
    changes = [100 * (values[2] / values[0] - 1) for values in series]
    fig, ax = panel("c   Time change vs. eager")
    ax.set(xlim=(-65, 29), xticks=[-40, -20, 0, 20], yticks=range(3),
           yticklabels=["First call", "CPU total", "910B total"])
    ax.set_xticklabels(["−40%", "−20%", "0%", "+20%"])
    ax.axvline(0, color=INK, lw=.9, zorder=1)
    ax.barh(range(3), changes, height=.32, color=RUST, zorder=2)
    for i, delta in enumerate(changes):
        ax.text(delta + (-.8 if delta < 0 else .8), i, f"{delta:+.1f}%".replace("-", "−"),
                va="center", ha="right" if delta < 0 else "left", color=RUST, weight="bold")
    fig.text(.04, .035, "Streaming change · first call measured on CPU", fontsize=9.7)
    save(fig, args.out, "stream-time")


    with tarfile.open(args.archive, "r:gz") as archive:
        files = ["streaming-shapes-1", "streaming-shapes-16", "streaming-16-shapes-100-trials"]
        records = [json.load(archive.extractfile(f"streaming-comparison-final/{name}.json"))
                   for name in files]
    calls = [row["shapes"] * row["trials"] for row in records]
    mem = [row["peak_tree_rss"] / 1e6 for row in records]
    fig, ax = panel("d   Streaming at scale · CPU")
    ax.set(xlim=(0, 720), xticks=[0, 250, 500], yticks=range(3),
           yticklabels=[f"{n:,} calls" for n in calls])
    ax.barh(range(3), mem, height=.30, color=RUST)
    for i, value in enumerate(mem):
        ax.text(value + 10, i, f"{value:.1f}", va="center", color=RUST, weight="bold")
    fig.text(.04, .035, "Peak process-tree RSS · decimal MB", fontsize=9.7)
    save(fig, args.out, "stream-scale")


if __name__ == "__main__":
    main()
