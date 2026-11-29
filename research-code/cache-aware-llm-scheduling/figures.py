"""Render the portfolio's SVG figures from the published measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "measurements"
PAPER = "#fbf8f1"
INK = "#28251f"
MUTED = "#625e54"
LINE = "#d6cfc0"
RUST = "#9e4128"
GREEN = "#506438"
TINT = "#ecefdf"
PALE = "#f7e5d8"
GRAPHITE = "#59574d"
plt.rcParams.update({"font.family":"DejaVu Sans", "svg.fonttype":"none",
                     "pdf.fonttype":42, "axes.unicode_minus":True})

def sheet(width, height):
    f=plt.figure(figsize=(width/72,height/72),facecolor=PAPER)
    a=f.add_axes((0,0,1,1))
    a.set(xlim=(0,width),ylim=(height,0))
    a.axis("off")
    return f,a

def label(a,x,y,t,size=16,*,color=INK,bold=False,align="left"):
    a.text(x,y,t,ha=align,va="center",fontsize=size,weight="bold" if bold else "normal",color=color)

def line(a,x1,y1,x2,y2,color=LINE,width=1.2,**kwargs):
    a.plot([x1,x2],[y1,y2],color=color,lw=width,solid_capstyle="round",**kwargs)

def box(a,x,y,w,h,face,edge="none",r=0):
    if r:
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                   facecolor=face,edgecolor=edge,linewidth=1.2))
    else:
        a.add_patch(Rectangle((x,y),w,h,facecolor=face,edgecolor=edge,linewidth=1))

def arrow(a,x1,x2,y,c):
    line(a,x1,y,x2-6,y,c,2)
    a.add_patch(Polygon([(x2,y),(x2-7,y-4),(x2-7,y+4)],color=c))

def chip(a,x,y,n=5,scale=1):
    for i in range(n):
        box(a,x+scale*9*i,y,7*scale,12*scale,GREEN)
        box(a,x+scale*9*i,y+15*scale,7*scale,12*scale,"#9ba67c")

def matrix(a,x,y,s):
    for i in range(4):
        for j in range(3):
            box(a,x+i*s,y+j*s,s-1.7,s-1.7,RUST if (i+j)%3 else "#d0926d")

def emit(f,out,name,title,desc):
    path=out/(name+".svg")
    f.savefig(path, format="svg",metadata={"Date":None,"Title":title,"Description":desc})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
    plt.close(f)

def cover(out,transfer):
    last=transfer[-1]
    f,a=sheet(432,288)
    label(a,19,24,"Qwen3.8-27B",16,bold=True)
    label(a,413,24,"Ascend 910B2C",12,color=MUTED,align="right")
    line(a,19,42,413,42)
    for x,name in [(28,"Source replica"),(279,"Target replica")]:
        label(a,x+60,64,name,13,bold=True,align="center")
        box(a,x,79,120,47,"#fffdf8",LINE,7)
        chip(a,x+14,90,5,.9)
        line(a,x+68,87,x+68,117)
        matrix(a,x+78,91,7)
    arrow(a,153,274,102,RUST)
    label(a,213,87,"copy state",12,color=RUST,align="center",bold=True)
    line(a,19,148,413,148)
    label(a,20,173,"First token at a 6,144-token prefix",14,bold=True)
    for y,name,val,color in [(203,"Recompute",float(last['cold']),GRAPHITE),(243,"Copy + resume",float(last['fresh']),RUST)]:
        label(a,20,y,name,12)
        box(a,139,y-6.5,val*99,13,color)
        label(a,410,y,f"{val*1000:,.0f} ms",13,bold=True,align="right",color=color)
    emit(f,out,"cover","Moving a 6,144-token prefix between two replicas",
         "Cold execution took 1,844 ms to the first token. Export, import and resume took 324 ms.")

def mechanism(out):
    f,a=sheet(512,404)
    label(a,18,27,"One prefix, two kinds of state",20,bold=True)
    line(a,18,50,494,50)
    box(a,18,68,229,127,TINT,r=8);box(a,265,68,229,127,PALE,r=8)
    label(a,32,88,"Attention cache",16,bold=True,color=GREEN)
    label(a,279,88,"Recurrent state",16,bold=True,color=RUST)
    chip(a,33,112,12,1.08)
    label(a,33,163,"K and V for every",14);label(a,33,181,"token in the prefix",14)
    matrix(a,282,112,10)
    for i in range(4): box(a,355+i*12,128,9,12,RUST if i<3 else "#d0926d")
    label(a,279,163,"Final Gated DeltaNet",14);label(a,279,181,"and convolution states",14)
    for x in (130,379):
        line(a,x,195,x,209,MUTED,1.5)
    line(a,130,209,379,209,MUTED,1.5)
    line(a,256,209,256,222,MUTED,1.5)
    box(a,126,221,260,34,"#ede7db",r=6)
    label(a,256,238,"Checkpoint at prefix token L",14,bold=True,align="center")
    for x,w,name in [(18,123,"Source TP2"),(183,140,"Host memory"),(365,129,"Target TP2")]:
        box(a,x,280,w,104,"#fffdf9",LINE,6)
        label(a,x+w/2,300,name,15,bold=True,align="center")
        for i,c in [(0,GREEN),(1,RUST)]:
            y=326+i*32
            box(a,x+11,y-7,6,14,c)
            label(a,x+24,y,("Shard " if x==183 else "Rank ")+str(i),14,color=c)
    for y,c in [(326,GREEN),(358,RUST)]:
        arrow(a,141,180,y,c);arrow(a,323,362,y,c)
    emit(f,out,"mechanism","Rank-matched transfer of a hybrid prefix checkpoint",
         "Attention keys and values up to token L and the terminal recurrent states are packed separately on each TP rank. Each shard travels via host shared memory to the matching target rank.")

def transfer_chart(out,rows):
    f,a=sheet(512,380)
    label(a,19,27,"Time to first token",20,bold=True)
    label(a,19,52,"Two TP2 replicas · median of three paired runs",13,color=MUTED)
    base=304; left=74; right=468
    ys=lambda ms:base-ms*.101
    pos=lambda n:left+(n-512)/(6144-512)*(right-left)
    for val in [0,500,1000,1500,2000]:
        y=ys(val);line(a,left,y,right,y,LINE,.85)
        label(a,left-10,y,f"{val:,}",12,align="right",color=MUTED)
    label(a,20,80,"ms",13,color=MUTED)
    xx=[pos(int(r['length'])) for r in rows]
    for key,c,m in [('cold',GRAPHITE,'s'),('fresh',RUST,'o')]:
        yy=[ys(float(r[key])*1000) for r in rows]
        a.plot(xx,yy,color=c,lw=2.6,marker=m,markersize=7,markeredgecolor=PAPER,markeredgewidth=1,zorder=3)
    for x,row in zip(xx,rows):
        label(a,x,326,f"{int(row['length']):,}",12,color=MUTED,align="center")
    label(a,(left+right)/2,354,"Checkpoint length (tokens)",14,align='center')
    label(a,467,ys(float(rows[-1]['cold'])*1000)-14,"1,844 ms · Recompute",15,color=GRAPHITE,bold=True,align="right")
    label(a,467,ys(float(rows[-1]['fresh'])*1000)-16,"324 ms · Copy + resume",15,color=RUST,bold=True,align="right")
    emit(f,out,"transfer","First-token latency by prefix length",
         "Four measured prefix lengths from 512 to 6,144 tokens. Copy plus resume rises from 209 to 324 ms. Recomputing rises from 228 to 1,844 ms.")

def serving(out,d):
    f,a=sheet(512,373)
    label(a,18,27,"Latency and output throughput",20,bold=True)
    label(a,18,53,"Change from native serving (%)",14,color=MUTED)
    for x,m,c,name in [(27,'o',RUST,'Conversation'),(218,'s',GREEN,'Tool & Agent')]:
        a.plot(x,84,marker=m,color=c,markersize=7);label(a,x+12,84,name,14,bold=True,color=c)
    left=190;right=459
    xp=lambda v:left+(v+30)/35*(right-left)
    for tick in [-30,-20,-10,0,5]:
        x=xp(tick);line(a,x,112,x,322,GRAPHITE if tick==0 else LINE,1.2 if tick==0 else .8)
        label(a,x,342,str(tick).replace('-','−') if tick<=0 else '+5',12,color=MUTED,align="center")
    for y,name,key in [(130,"First token (P95)","p95_ttft_s"),(182,"Token interval (P95)","p95_itl_s"),(237,"Output tokens/s","output_tokens_s"),(293,"With setup¹","output_tokens_s_with_setup")]:
        label(a,18,y+3,name,14,bold=True)
        for off,k,c,m in [(-7,'conversation',RUST,'o'),(11,'toolagent',GREEN,'s')]:
            v=d[k]['combined']['mean'][key];x=xp(v);ly=y+off
            line(a,xp(0),ly,x,ly,c,2.1)
            a.plot(x,ly,marker=m,ms=6.3,color=c)
            # Keep every value on the outside edge of its own stem.
            label(a,x+(-7 if v<0 else 7),ly,f"{v:+.1f}".replace('-','−'),12,color=c,
                  align='right' if v<0 else 'left',bold=True)
    emit(f,out,"serving","Dynamic placement and routing across eight TP2 replicas",
         "P95 first-token latency changes by −27.5% and −7.8%. Output rate including checkpoint setup changes by −3.7% on both traces. Two reversed-order comparisons on the same requests.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);out=p.parse_args().output;out.mkdir(parents=True,exist_ok=True)
    with (DATA/'checkpoint-transfer.csv').open() as stream: rows=list(csv.DictReader(stream))
    cover(out,rows);mechanism(out);transfer_chart(out,rows)
    serving(out,json.loads((DATA/'screen-comparison.json').read_text()))
