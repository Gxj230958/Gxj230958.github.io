"""Draw the project cover, measured GDN route and matched pause comparisons."""

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

INK = "#203849"
MUTED = "#49616e"
TEAL = "#007772"
GOLD = "#ab6419"
WARM = "#f6d9a4"
NEUTRAL = ["#a6bdcc", WARM, "#83b8ae", "#b9a9c5"]
PAPER = "#f8faf9"
LIGHT = "#d9e2e4"
HERE = Path(__file__).resolve().parent

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "svg.fonttype": "none",
                     "pdf.fonttype": 42, "hatch.linewidth": .65, "axes.linewidth": .65})


def canvas(w, h, bg="white"):
    fig = plt.figure(figsize=(w / 100, h / 100), facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, s, size=15, color=INK, bold=False, align="left"):
    return ax.text(x, y, s, ha=align, va="center", fontsize=size * .72,
                   color=color, weight="bold" if bold else "normal")


def box(ax, x, y, w, h, fill, edge="none", lw=.8, hatch=None):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                           linewidth=lw, hatch=hatch))


def stroke(ax, x, y, xx, yy, color=MUTED, lw=.9, style="-"):
    ax.plot([x, xx], [y, yy], color=color, linewidth=lw, linestyle=style,
            solid_capstyle="round")


def arrow(ax, start, end, color=TEAL):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                color=color, linewidth=1.15, shrinkA=0, shrinkB=0))


def tile(ax, x, y, w, h, rank, grid=False):
    box(ax, x, y, w, h, NEUTRAL[rank], GOLD if rank == 1 else "#67838c", .65)
    if rank == 1:
        # Clip each diagonal to the shard itself, including in PDF vector output.
        offset = 7.0
        while offset < w + h:
            x1, x2 = max(0, offset-h), min(w, offset)
            stroke(ax, x+x1, y+offset-x1, x+x2, y+offset-x2, GOLD, .55)
            offset += 10.0
    if grid:
        for i in (1, 2, 3):
            stroke(ax, x + w*i/4, y, x + w*i/4, y+h, "white", .45)


def save(fig, output, name, title, description, cover=False):
    svg = output / (name + ".svg")
    fig.savefig(svg, metadata={"Title": title, "Description": description, "Date": None})
    fig.savefig(output / (name + ".pdf"), metadata={"Title": title, "Author": "Xingjian Guo"})
    fig.savefig(output / (name + ".png"), dpi=300)
    plt.close(fig)
    if cover:
        svg.write_text(re.sub(r'width="[\d.]+pt" height="[\d.]+pt"',
                              'width="600" height="400"', svg.read_text(), count=1))


def cover(output, full, local):
    fig, ax = canvas(600, 400, PAPER)
    label(ax, 33, 32, "Qwen3.8-27B", 20, bold=True)
    label(ax, 567, 32, "Ascend 910B2C  /  TP4", 15, MUTED, align="right")
    stroke(ax, 33, 53, 567, 53, LIGHT)
    label(ax, 38, 78, "Trainer", 16, bold=True)
    label(ax, 384, 78, "Live weights", 16, bold=True)
    # Q/K/V occupy separate intervals in source order. Each has four equal row shards.
    for nm, left, slab in [("Q",44,32),("K",88,32),("V",132,96)]:
        label(ax,left+slab/2,101,nm,15,MUTED,True,align="center")
        for r in range(4):
            tile(ax,left,116+r*32,slab,32,r,grid=True)
    stroke(ax,44,252,228,252,LIGHT)
    label(ax,136,262,"Fused QKV projection",13,MUTED,align="center")
    for r in range(4):
        y=109+40*r
        c=GOLD if r==1 else "#78919a"
        # Four independent links fan out from the sender. The traced rank is hatched.
        target_y=y+11
        start_y=132+32*r
        ax.plot([231,242,315,356],[start_y,start_y,target_y,target_y],
                color=c,lw=1.8 if r==1 else .9)
        arrow(ax,(355,target_y),(374,target_y),c)
        for j,w in enumerate((14,14,42)):
            offset=(0,18,36)[j]
            tile(ax,387+offset,y,w,22,r,grid=True)
        label(ax, 484, target_y, f"Rank {r}", 15, c, r==1)
    label(ax, 289, 248, "HCCL", 14, MUTED, align="center")
    stroke(ax, 33, 272, 567, 272, LIGHT)
    label(ax, 38, 297, "Payload per receiver", 17, bold=True)
    for y, name, amount, color in [(327,"Broadcast",full,"#8499a8"),
                                    (359,"Rank-local",local,TEAL)]:
        label(ax, 38, y, name, 16)
        box(ax, 172, y-6, 285*(amount/full), 12, color)
        label(ax, 563, y, f"{amount:.2f} GiB", 17, color=INK, bold=True, align="right")
    save(fig,output,"rank-local-cover","Rank-local policy updates",
         "A fused projection supplies four rollout ranks. Each rank receives 12.83 GiB per update instead of 50.96 GiB.",True)


def mechanism(output, pieces, remainder, mobile=False):
    w,h=(430,340) if mobile else (710,332)
    fig,ax=canvas(w,h)
    x=19 if mobile else 30
    width=w-2*x
    unit=width/100
    label(ax,x,19,"Gated DeltaNet  /  layer 0",16,TEAL,True)
    label(ax,w-x,19,"TP4  ·  BF16",14,MUTED,align="right")
    label(ax,x,50,"Checkpoint rows",17,bold=True)
    label(ax,w-x,50,"100 MiB",15,MUTED,align="right")
    row_y=96
    rank=1
    for j, section in enumerate("QKV"):
        seg=[(p["pieces"][j][0]/2**20,p["pieces"][j][1]/2**20) for p in pieces]
        start=seg[0][0]
        stop=sum(seg[-1])
        label(ax,x+(start+stop)*unit/2,77,section,16,bold=True,align="center")
        for r,(a,n) in enumerate(seg):
            tile(ax,x+unit*a,row_y,n*unit,25,r)
    end_y=191
    total=sum(n for _,n in pieces[rank]["pieces"])/2**20
    dest=x+unit*(100-total)/2
    for start,length in pieces[rank]["pieces"]:
        a=start/2**20
        n=length/2**20
        ax.add_patch(Polygon([(x+a*unit,row_y+26),(x+(a+n)*unit,row_y+26),
                              (dest+n*unit,end_y),(dest,end_y)],closed=True,
                             facecolor="#f7e5bf",edgecolor=GOLD,linewidth=.7))
        tile(ax,dest,end_y,n*unit,24,rank)
        dest+=n*unit
    label(ax,x+width/2,236,"Rank 1 live projection   ·   5 + 5 + 15 MiB",15,bold=True,align="center")
    stroke(ax,x,258,w-x,258,LIGHT)
    label(ax,x,282,"Shared inputs",15,bold=True)
    x0=x+(120 if mobile else 165)
    stroke(ax,x0,282,x0+36,282,MUTED)
    for r in range(4):
        bx=x0+50+18*r
        box(ax,bx,275,13,14,"#e4eaec",MUTED,.6)
    label(ax,x,311,f"Common HCCL broadcast   ·   {remainder:.3f} GiB per receiver",14,MUTED)
    save(fig,output,"gdn-route"+("-mobile" if mobile else ""),"Three input intervals, one destination rank",
         "For rank 1 the 100 MiB source contributes 5 MiB of Q, 5 MiB of K and 15 MiB of V.")


def pauses(output, performance, mobile=False):
    rows, columns = (2, 1) if mobile else (1, 2)
    fig, axes = plt.subplots(rows, columns, figsize=(3.95, 5.55) if mobile else (7.3, 3.25),
                             squeeze=False)
    fig.subplots_adjust(left=.16 if mobile else .09, right=.975,
                        top=.89 if mobile else .78, bottom=.075 if mobile else .15,
                        wspace=.26, hspace=.52)
    width = .34
    for ax, tp in zip(axes.flat, (2, 4)):
        group = performance[f"tp{tp}-128"]
        pairs = group["pairs"]
        positions = list(range(len(pairs)))
        for method, offset, fill, edge, legend in (
            ("baseline", -.19, "#efd6ab", "#856536", "Bounded broadcast"),
            ("optimized", .19, TEAL, "#005c58", "Rank-local segments"),
        ):
            seconds = [pair[method]["pause_ms"] / 1000 for pair in pairs]
            ax.bar([x + offset for x in positions], seconds, width=width,
                   color=fill, edgecolor=edge, linewidth=.8, label=legend, zorder=2)
        reduction = group["aggregate"]["pause_reduction_pct"]["median"]
        ax.set_title(f"TP{tp}   −{reduction:.1f}%", loc="left", fontsize=12,
                     fontweight="bold", color=INK, pad=7)
        ax.set_xlim(-.55, len(pairs)-.45)
        ax.set_ylim(0, 2.5)
        ax.set_yticks([0, .5, 1, 1.5, 2, 2.5], ["0", "0.5", "1.0", "1.5", "2.0", "2.5"])
        ax.set_xticks(positions, [f"Pair {p['pair'].upper()}" for p in pairs])
        if mobile or tp == 2:
            ax.set_ylabel("Update pause (s)", color=INK, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, linewidth=.65)
        ax.tick_params(axis="both", colors=MUTED, labelsize=8.5, length=0, pad=4)
        for spine in ("top", "left", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#92a4aa")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .999),
               ncol=2, frameon=False, fontsize=9, handlelength=1.3, columnspacing=1.3)
    save(fig, output, "paired-pauses" + ("-mobile" if mobile else ""),
         "Steady-state full-update pause by transport",
         "Paired bars show median update pause on the same devices for bounded broadcast "
         "and rank-local segments. Both panels start at zero and use the same scale.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"figures")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    results=json.loads((HERE/"results.json").read_text())
    total=json.loads((HERE/"inventory.json").read_text())["online_payload_bytes"]/2**30
    run=json.loads((HERE/"runs/tp4-segments-c.json").read_text())["direct_transfer"]
    pieces=run["routes"]["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    receiver=run["receivers"][0]
    cover(args.output,total,(receiver["direct_bytes"]+receiver["remainder_bytes"])/2**30)
    for mobile in (False,True):
        mechanism(args.output,pieces,receiver["remainder_bytes"]/2**30,mobile)
        pauses(args.output,results["performance"],mobile)


if __name__=="__main__":
    main()
