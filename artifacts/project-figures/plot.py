"""Regenerate the measurement plots from the repository root with Python 3."""
import csv
import json
from pathlib import Path
from html import escape
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/figures'
INK, MUTED, GRID, PALE = '#142e49', '#465e77', '#cfdeeb', '#eff4fa'
BLUE, TEAL, GOLD, PURPLE, RED = '#275dc1', '#007b6b', '#bc5712', '#7045b6', '#b33e44'
SKY, MINT, SAND, LILAC = '#deebff', '#d6f4ea', '#ffead3', '#efe6ff'


def rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class Plot:
    def __init__(self, height, title, desc):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 {height}" '
            f'width="1120" height="{2*height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f'<rect width="560" height="{height}" fill="#fff"/>',
            '<g font-family="Arial, Liberation Sans, sans-serif" font-variant-numeric="tabular-nums">'
        ]

    def t(self, x, y, label, size=15, color=INK, bold=False, anchor='start'):
        weight = ' font-weight="bold"' if bold else ''
        self.items.append(f'<text x="{x:g}" y="{y:g}" dy=".34em" font-size="{size}" '
                          f'fill="{color}"{weight} text-anchor="{anchor}">{escape(str(label))}</text>')

    def mid(self, x, y, *args):
        self.t(x, y, *args, anchor='middle')

    def end(self, x, y, *args):
        self.t(x, y, *args, anchor='end')

    def box(self, x, y, w, h, fill, radius=0, stroke='none'):
        self.items.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                          f'rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def path(self, d, color=GRID, width=1, fill='none', dash=''):
        style = f' stroke-dasharray="{dash}"' if dash else ''
        self.items.append(f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="{fill}"{style}/>')

    def dot(self, x, y, color, r=5, fill=None):
        self.items.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" stroke="{color}" '
                          f'stroke-width="2" fill="{fill or color}"/>')

    def rule(self, y):
        self.path(f'M15 {y}H545')

    def heading(self, y, title, note=''):
        self.t(15, y, title, 17, INK, True)
        self.end(545, y, note, 14, MUTED)

    def save(self, slug):
        (OUT / f'{slug}.svg').write_text('\n'.join(self.items + ['</g>', '</svg>', '']))


def migration():
    # Full-shape coverage in the benchmark's device campaign. See links in the article.
    p = Plot(268, 'Ascend 910B validation', 'Each tile represents a task. Gray tiles mark incomplete tasks. The lower strip divides all 28 incomplete tasks by cause.')
    p.heading(23, 'Checked and timed on every shape', '73 of 101 tasks')
    for i, (name, k, n, color) in enumerate([
        ('Single op', 32, 36, BLUE), ('Fused', 24, 35, TEAL), ('Multi-stage', 17, 30, PURPLE)
    ]):
        y = 58 + i * 34
        p.t(15, y, name, 15, INK, True)
        for j in range(n):
            p.box(130 + j * 9.4, y-10, 7.6, 20, color if j < k else GRID, 1)
        p.end(545, y, f'{k} / {n}', 15, color, True)
    p.rule(153)
    p.heading(176, 'Why 28 tasks fell short')
    x = 15
    for n, color in [(15, RED), (6, GOLD), (5, PURPLE), (1, BLUE), (1, TEAL)]:
        w = n * 530 / 28
        p.box(x, 197, w-1, 24, color)
        p.mid(x+w/2, 209, n, 14, '#fff', True)
        x += w
    for x, label, color in [(15,'Numerical',RED), (129,'Compile',GOLD), (225,'Blocker',PURPLE), (316,'Device',BLUE), (419,'Contract',TEAL)]:
        p.box(x, 238, 10, 10, color)
        p.t(x+15, 243, label, 14, MUTED)
    p.save('migration-coverage')

    # CPU and device observations reported in the linked streaming experiment.
    p = Plot(283, 'Streaming reduces storage at a time cost', 'CPU trials use 24.20 KB of temporary files with streaming. On Ascend, lazy evaluation has the lowest host memory. Elapsed time increases for both streaming tests versus eager.')
    p.heading(23, 'Host memory on the 910B task', 'Peak process-tree RSS')
    for i, (label, gb, color) in enumerate([('Eager',15.66,BLUE), ('Lazy',2.89,PURPLE), ('Streaming',4.99,TEAL)]):
        y = 57 + i*31
        p.t(15,y,label,15,color,True)
        p.box(126,y-8,gb*20,16,color,2)
        p.t(137+gb*20,y,f'{gb:.2f} GB',14,INK,True)
    p.rule(146)
    p.heading(170, 'Streaming vs. eager', 'Elapsed time change')
    p.path('M419 188V268', MUTED, 1.4)
    for i, (label, change) in enumerate([('CPU · first call',-35.3), ('CPU · full run',7.3), ('910B · full run',2.9)]):
        y = 200+i*28
        color = TEAL if change<0 else GOLD
        p.t(15,y,label,14)
        p.box(419+min(0,change*5),y-7,abs(change*5),14,color)
        p.t(419+change*5+(9 if change>0 else -9),y,f'{change:+.1f}%'.replace('-','−'),14,color,True,'start' if change>0 else 'end')
    p.save('migration-streaming')


def cache():
    table = rows('research-code/cache-aware-llm-scheduling/measurements/checkpoint-transfer.csv')
    p = Plot(274, 'First token after a cache miss', 'Median time to first token with a source checkpoint already available, compared with recomputing the prefix.')
    p.heading(23,'First token after a cache miss','Median of 3 trials')
    for x, label, color in [(15,'Tokens',MUTED), (504,'State',MUTED)]:
        p.t(x,58,label,14,color,True)
    for x,label,c in [(116,'Transfer + resume',TEAL),(300,'Recompute',GOLD)]:
        p.dot(x,58,c,5,'white' if c==GOLD else c)
        p.t(x+13,58,label,14,c,True)
    for tick in range(5):
        x = 90 + 85*tick
        p.path(f'M{x} 82V232',GRID,1)
        p.mid(x,251,str(500*tick) if tick<4 else '2,000 ms',13,MUTED)
    for i,row in enumerate(table):
        y = 95+i*42
        a,b = [float(row[key])*1000 for key in ('fresh','cold')]
        x1,x2 = 90+.170*a,90+.170*b
        p.t(15,y,f"{int(row['length']):,}",15,INK,True)
        p.path(f'M{x1:g} {y}H{x2:g}', '#91a8c1',3)
        p.dot(x2,y,GOLD,5,'white')
        p.dot(x1,y,TEAL,4)
        p.end(x1-10,y,f'{a:,.0f}',13,TEAL,True)
        p.t(x2+10,y,f'{b:,.0f}',13,GOLD,True)
        p.end(545,y,f"{int(row['bytes'])/2**20:.1f} MiB",13,MUTED)
    p.save('cache-transfer')

    table = rows('research-code/cache-aware-llm-scheduling/measurements/checkpoint-serving.csv')
    p = Plot(245,'Mooncake serving tradeoffs','Changes from prefix-affinity routing to dynamic placement. Time to first token falls in both windows. Throughput including setup falls in both.')
    p.heading(22,'Change vs. prefix affinity','Mean of two paired replays')
    p.path('M433 62V225',MUTED,1.2)
    p.mid(433,51,'0',12,MUTED)
    for i,(family,title) in enumerate([('conversation','Conversation'), ('toolagent','Tool & Agent')]):
        a,b = [[r for r in table if r['arm']==arm and r['family']==family] for arm in ('baseline','combined')]
        p.t(15,55+i*99,title,16,INK,True)
        for j,(key,label) in enumerate([('p95_ttft_s','P95 first token'), ('output_tokens_s','Tokens/s'), ('output_tokens_s_including_setup','Tokens/s with setup')]):
            value = mean(100*(float(v[key])/float(u[key] or u['output_tokens_s'])-1) for u,v in zip(a,b))
            y = 81+99*i+22*j
            c = TEAL if (value<0)==(j==0) else GOLD
            p.t(15,y,label,14,MUTED)
            p.box(433+min(value,0)*8,y-6,8*abs(value),12,c)
            p.end(545,y,f'{value:+.1f}%'.replace('-','−'),15,c,True)
    p.save('cache-serving')


def moe():
    base = 'artifacts/moe-branch-rounding/analysis/'
    trace = rows(base+'qwen-hot-dx-tasks.csv')
    p = Plot(264,'Qwen3 input-gradient trace','Times start at each lane’s first device task. The grouped trace is expanded below to distinguish packing, native matmul and combination.')
    p.heading(22,'128 hot rows · input gradient', 'Device trace')
    colors = dict(Slice=BLUE, GMM=PURPLE, Add=RED, Pack=TEAL, Combine=GOLD)
    for x,name in [(15,'Slice'),(117,'GMM'),(225,'Add'),(315,'Pack'),(410,'Combine')]:
        p.box(x,46,13,13,colors[name],2)
        p.t(x+20,53,name,14)
    for i,arm in enumerate(['B','C']):
        tasks = [r for r in trace if r['arm']==arm]
        end = max(float(r['relative_start_us'])+float(r['duration_us']) for r in tasks)
        y = 89+44*i
        p.t(15,y,('Separate','Grouped')[i],15,INK,True)
        for row in tasks:
            p.box(111+float(row['relative_start_us'])*.235,y-12,float(row['duration_us'])*.235,24,colors[row['task']])
        p.t(122+end*.235,y,f'{end/1000:.3f} ms',14,INK,True)
    p.path('M111 149L17 189M164 149L543 189',GRID,1.5,'none','5 3')
    p.mid(280,175,'Grouped lane enlarged',14,MUTED)
    for r in tasks:
        x = 15+530*float(r['relative_start_us'])/end
        w = 530*float(r['duration_us'])/end
        p.box(x,194,w,27,colors[r['task']])
        p.mid(x+w/2,207,r['task'],15,'white',True)
        p.mid(x+w/2,239,f"{float(r['duration_us']):.1f} µs",14,INK,True)
    p.save('moe-trace')

    p = Plot(277,'When does grouping pay off?', 'The grouped Mixtral block is slower at 32,768 rows. Longer native matrix products outweigh savings in staging on the device.')
    p.heading(22,'Mixtral · block time saved','Pretrained router')
    p.path('M176 47V140',MUTED,1.25)
    for i,(label,value) in enumerate([('128',28.58),('8,192',3.96),('32,768',-1.20)]):
        y = 60+i*33
        c = TEAL if value>0 else RED
        p.t(15,y,label+' rows',15)
        p.box(176+min(0,value)*9.5,y-9,abs(value)*9.5,18,c,1)
        p.t(186+max(0,value)*9.5,y,f'{value:+.2f}%'.replace('-','−'),15,c,True)
    p.rule(154)
    p.heading(177,'Device work at 32,768 rows','Grouped − separate')
    profile = rows(base+'profile.csv')
    a,b = [r for r in profile if r['case']=='32768-text']
    staging = float(b['pack_ms'])+float(b['combine_ms'])-float(a['slice_ms'])
    native = float(b['gmm_ms'])-float(a['gmm_ms'])
    p.path('M230 198V260',MUTED,1.25)
    for y,label,v,c in [(213,'Input staging',staging,TEAL),(246,'Native matmuls',native,RED)]:
        p.t(15,y,label)
        p.box(230+min(0,v)*19,y-8,abs(v)*19,16,c)
        p.t(240+max(0,v)*19,y,f'{v:+.2f} ms'.replace('-','−'),15,c,True)
    p.save('moe-crossover')

    p = Plot(226,'Actor updates across three matched sessions','Percentage decrease in median actor update time with 95% paired bootstrap intervals. The full patch changes multiple operations.')
    p.heading(22,'Actor update time saved','95% paired bootstrap CI')
    for k in range(6):
        x = 151+42*k
        p.path(f'M{x} 46V190',GRID)
        p.mid(x,205,f'{k}%',13,MUTED)
    estimates = [('Full patch',4.49,4.08,4.80)]
    for r in rows(base+'actor.csv'):
        if r['layers']=='24':
            estimates.append((f"dX only · {r['session'][-1]}",*[float(r[k]) for k in ('savings_pct','low_pct','high_pct')]))
    for i,(name,v,lo,hi) in enumerate(estimates):
        y = 61+i*37
        c = PURPLE if i==0 else TEAL
        p.t(15,y,name,15,c,True)
        p.path(f'M{151+42*lo:g} {y}H{151+42*hi:g}',c,3)
        for edge in (lo,hi):
            p.path(f'M{151+42*edge:g} {y-6}v12',c,2)
        p.dot(151+42*v,y,c,4)
        p.end(545,y,f'{v:.2f}%  [{lo:.2f}, {hi:.2f}]',14,INK,True)
    p.save('moe-actor')


def pairs(p, data, y, low, high, unit, decimals):
    """Paired dot plots show within-session differences, with explicit endpoints."""
    for x in (104, 266.5, 429):
        p.path(f'M{x} {y-14}v{32*len(data)-5}', GRID, 1, 'none', '4 4')
    for i,(label,a,b) in enumerate(data):
        at = y+32*i
        x1,x2 = [104+325*(val-low)/(high-low) for val in (b,a)]
        p.t(15,at,label,14,MUTED)
        p.path(f'M{x1:g} {at}H{x2:g}',GRID,4)
        p.dot(x1,at,TEAL)
        p.dot(x2,at,BLUE,5,'white')
        p.end(x1-12,at,f'{b:.{decimals}f}',14,TEAL,True)
        p.t(x2+12,at,f'{a:.{decimals}f}',14,BLUE,True)
    for fraction in (0,.5,1):
        x = 104+325*fraction
        p.mid(x,y+len(data)*32,f'{low+fraction*(high-low):g} {unit}',13,MUTED)


def updates():
    result = json.loads((ROOT/'research-code/online-weight-updates/qwen38-27b/results.json').read_text())
    p = Plot(454,'Matched policy update pauses','Every session pair favors rank-local transfer on the same cards. Both groups use the same time scale.')
    p.heading(21,'Pause per weight update','Qwen3.8-27B')
    for x, label, c in [(21,'Rank-local segments',TEAL),(288,'Bounded broadcast',BLUE)]:
        p.dot(x,55,c,5,c if c==TEAL else 'white')
        p.t(x+14,55,label,15,c,True)
    for tp,y in [(2,93),(4,301)]:
        group = result['performance'][f'tp{tp}-128']
        pct = group['aggregate']['pause_reduction_pct']['median']
        p.box(15,y-14,530,28,PALE,2)
        p.t(22,y,f'TP{tp}',15,INK,True)
        p.end(537,y,f'{pct:.1f}% shorter',15,TEAL,True)
        pairs(p,[('Pair '+r['pair'].upper(),r['baseline']['pause_ms']/1000,r['optimized']['pause_ms']/1000)
                 for r in group['pairs']],y+35,0.9,2.4,'s',3)
    p.save('updates-pairs')

    frontier = result['capacity']['tp1_frontier']
    p = Plot(228,'Cache capacity during a policy switch','An in-place load lowers transient memory. The largest passing workload holds 14,677 more tokens.')
    p.heading(22,'Extra memory for the update','TP1 · MiB')
    for i,(name,mem,tokens,c) in enumerate([('Native load',2435,frontier['native']['highest_passing']['tokens'],BLUE), ('Streaming',67.4,frontier['stream']['highest_passing']['tokens'],TEAL)]):
        y = 58+32*i
        p.t(15,y,name,15,c,True)
        p.box(141,y-9,303*mem/2435,18,c,1)
        p.t(152+303*mem/2435,y,f'{mem:,}',15,INK,True)
        p.t(15,y+115,name,15,c,True)
        p.box(141,y+106,303*tokens/54954,18,c,1)
        p.t(152+303*tokens/54954,y+115,f'{tokens:,}',15,INK,True)
    p.rule(115)
    p.heading(139,'Largest passing cache','Aggregate tokens')
    p.save('updates-capacity')


def adam():
    # Gxj230958/numa-optimizer-offload/results/cpu_adam_comparison/summary.json
    p = Plot(314,'DeepSpeed CPU Adam paired step medians','Each row compares the same seed with and without releasing the GIL. Optimizer savings closely track complete-step savings.')
    p.heading(22,'Complete training step','Qwen3-0.6B · 4 workers')
    for x,label,c in [(21,'GIL released',TEAL),(302,'GIL held',BLUE)]:
        p.dot(x,55,c,5,c if c==TEAL else 'white')
        p.t(x+14,55,label,15,c,True)
    data = [(729.218,636.851,574.311,483.665),(720.792,626.290,569.253,470.199),(723.128,625.298,571.126,473.570)]
    pairs(p,[(f'{i+700}',a,b) for i,(a,b,_,_) in enumerate(data)],89,600,750,'ms',1)
    p.t(15,185,'Seed',13,MUTED)
    p.rule(207)
    for x,label in [(15,'Seed'),(128,'Step saved'),(277,'Optimizer saved'),(465,'Speedup')]:
        p.t(x,226,label,13,MUTED,True)
    for i,(a,b,c,d) in enumerate(data):
        y = 246+i*21
        p.t(15,y,700+i,14)
        p.t(128,y,f'{a-b:.1f} ms',14)
        p.t(277,y,f'{c-d:.1f} ms',14)
        p.t(465,y,f'{a/b:.3f}×',14,TEAL,True)
    p.save('adam-pairs')


def kmeans():
    # Gxj230958/ascend-flash-kmeans/research/REPORT.md, complete iterations and Wan features.
    p = Plot(283,'Five Lloyd iterations on Gaussian mixtures','Time stays near 274 ms across the three skew levels. The tuned and smaller-block FP16 baselines respond differently to cluster imbalance.')
    p.heading(22,'Five iterations · mean time (ms)','Dominant source probability')
    for tick in [0,500,1000,1500]:
        y = 238-tick*.12
        p.end(65,y,f'{tick:,}',13,MUTED)
        p.path(f'M76 {y:g}H376',GRID)
    for x,name in zip((83,238,362),('Uniform','50%','90%')):
        p.mid(x,261,name,14,INK,True)
    for name,data,c in [('Small blocks',[755.29,1042.47,1444.44],PURPLE),('Tuned FP16',[747.11,752.54,768.59],BLUE),('Streaming',[274.26,274.40,274.67],TEAL)]:
        points = list(zip([83,238,362],[238-v*.12 for v in data]))
        p.path('M'+' '.join(f'{x} {y:g}' for x,y in points),c,3)
        for x,y in points:
            p.dot(x,y,c,5,'white' if c==PURPLE else c)
        p.t(389,y-8,name,15,c,True)
        p.t(389,y+12,f'{data[-1]:,.2f} ms',14,MUTED)
    p.save('kmeans-skew')

    p = Plot(243,'Wan2.1 query features','Ten iterations on each of 27 feature tensors under three seeds. One stripe has the lowest measured peak allocation.')
    p.heading(24,'Wan2.1 · ten iterations','27 tensors × 3 seeds')
    p.mid(262,63,'Mean time (ms)',15,INK,True)
    p.mid(458,63,'Peak (MiB)',15,INK,True)
    for i,(name,t,mem,c) in enumerate([('PyTorch FP16',65.33,164.11,BLUE),('PyTorch FP32',79.10,164.11,PURPLE),('One stripe',36.08,40.95,TEAL),('Eight stripes',36.21,54.16,GOLD)]):
        y = 97+i*40
        p.t(15,y,name,15,c,True)
        for x,value,high in [(163,t,80),(364,mem,170)]:
            p.box(x,y-9,110*value/high,18,c,1)
            p.end(x+181,y,f'{value:.2f}',14,INK,True)
    p.save('kmeans-wan')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    migration()
    cache()
    moe()
    updates()
    adam()
    kmeans()
