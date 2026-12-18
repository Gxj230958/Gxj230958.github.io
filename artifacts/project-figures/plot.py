"""Regenerate the measurement plots from the repository root with Python 3."""
import csv
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets/figures'
SANS = 'Arial, Liberation Sans, sans-serif'
SERIF = 'Georgia, Times New Roman, Liberation Serif, serif'
MONO = 'ui-monospace, Menlo, Consolas, Liberation Mono, monospace'


@dataclass(frozen=True)
class Style:
    ink: str
    muted: str
    grid: str
    paper: str = '#fff'
    body: str = SANS
    display: str = SANS


# Project-specific printing and typography. Series colors live with the data.
TRITON = Style('#222426', '#505659', '#d5dadc', display=MONO)
CACHE = Style('#263633', '#596660', '#d9dcd1', '#fffdf8', display=SERIF)
MOE = Style('#292638', '#545163', '#d6d4df', body=SERIF, display=SERIF)
WEIGHTS = Style('#202335', '#53566c', '#dbdeeb')
ADAM = Style('#282824', '#52534b', '#d7d6cc', '#faf9f4', MONO, MONO)
KMEANS = Style('#23322c', '#465b50', '#d2ddd5')


def rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class Plot:
    def __init__(self, style, height, title, desc):
        self.style = style
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 {height}" '
            f'width="1120" height="{2*height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f'<rect width="560" height="{height}" fill="{style.paper}"/>',
            f'<g font-family="{style.body}" font-variant-numeric="tabular-nums">'
        ]

    def t(self, x, y, label, size=15, color=None, bold=False, anchor='start', font=None):
        weight = ' font-weight="bold"' if bold else ''
        face = f' font-family="{font}"' if font else ''
        self.items.append(f'<text x="{x:g}" y="{y:g}" dy=".34em" font-size="{size}" '
                          f'fill="{color or self.style.ink}"{weight}{face} '
                          f'text-anchor="{anchor}">{escape(str(label))}</text>')

    def mid(self, x, y, *args, **kw):
        self.t(x, y, *args, anchor='middle', **kw)

    def end(self, x, y, *args, **kw):
        self.t(x, y, *args, anchor='end', **kw)

    def box(self, x, y, w, h, fill, radius=0, stroke='none'):
        self.items.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                          f'rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def path(self, d, color=None, width=1, fill='none', dash=''):
        style = f' stroke-dasharray="{dash}"' if dash else ''
        self.items.append(f'<path d="{d}" stroke="{color or self.style.grid}" '
                          f'stroke-width="{width}" fill="{fill}"{style}/>')

    def dot(self, x, y, color, r=5, fill=None):
        self.items.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" stroke="{color}" '
                          f'stroke-width="2" fill="{fill or color}"/>')

    def marker(self, x, y, color, shape, r=5, fill=None):
        if shape == 'circle':
            self.dot(x, y, color, r, fill)
            return
        offsets = {
            'triangle': [(0, -1.2), (1.1, .9), (-1.1, .9)],
            'diamond': [(0, -1.2), (1.2, 0), (0, 1.2), (-1.2, 0)],
            'square': [(-1, -1), (1, -1), (1, 1), (-1, 1)],
        }
        points = ' '.join(f'{x+r*i:g} {y+r*j:g}' for i, j in offsets[shape])
        self.path(f'M{points}Z', color, 1.8, fill or color)

    def rule(self, y):
        self.path(f'M15 {y}H545')

    def heading(self, y, title, note='', size=17):
        self.t(15, y, title, size, self.style.ink, True, font=self.style.display)
        self.end(545, y, note, 14, self.style.muted)

    def save(self, slug):
        (OUT / f'{slug}.svg').write_text('\n'.join(self.items + ['</g>', '</svg>', '']))


def migration():
    # Full-shape coverage in the benchmark's device campaign.
    red, petrol, yellow = '#d53b22', '#006d87', '#f0ad13'
    p = Plot(TRITON, 280, 'Ascend 910B validation',
             'Each tile is a task. Gray tiles indicate incomplete tasks. The lower strip groups those tasks by cause.')
    p.box(0, 0, 560, 43, TRITON.ink)
    p.t(15, 21, 'Checked and timed on every shape', 16, '#fff', True)
    p.end(545, 21, '73 / 101', 20, '#ffcd44', True, font=MONO)
    for i, (name, k, n, color) in enumerate([
        ('Single op', 32, 36, red), ('Fused', 24, 35, petrol), ('Multi-stage', 17, 30, yellow)
    ]):
        y = 69 + i * 34
        p.t(15, y, name, 15, TRITON.ink, True)
        for j in range(n):
            # Group tasks in sixes so readers can count them at a glance.
            p.box(129 + j * 8.8 + (j//6)*3, y-10, 7.1, 20, color if j < k else TRITON.grid)
        p.end(545, y, f'{k} / {n}', 16, TRITON.ink, True, font=MONO)
    p.rule(165)
    p.heading(188, 'Why 28 tasks fell short')
    x = 15
    for n, color in [(15, red), (6, petrol), (5, yellow), (1, '#6e525e'), (1, '#545e36')]:
        w = n * 530 / 28
        p.box(x, 209, w-1, 24, color)
        p.mid(x+w/2, 221, n, 14, TRITON.ink if color == yellow else '#fff', True)
        x += w
    labels = [(15, 'Numerical', red), (129, 'Compile', petrol), (225, 'Blocker', yellow),
              (316, 'Device', '#6e525e'), (419, 'Contract', '#545e36')]
    for x, label, color in labels:
        p.box(x, 250, 10, 10, color)
        p.t(x+15, 255, label, 14, TRITON.muted)
    p.save('migration-coverage')

    p = Plot(TRITON, 286, 'Streaming reduces storage at a time cost',
             'Lazy evaluation uses the least host memory on Ascend. Streaming increases total time on both workloads.')
    p.heading(23, 'Host memory on the 910B', 'Peak process-tree RSS')
    for i, (label, gb, color) in enumerate([('Eager', 15.66, red), ('Lazy', 2.89, yellow),
                                            ('Streaming', 4.99, petrol)]):
        y = 58 + i*31
        p.t(15, y, label, 15, TRITON.ink, True)
        p.box(126, y-8, gb*20, 16, color)
        for j in range(1, int(gb)+1):
            p.path(f'M{126+j*20} {y-8}v5', '#fff', 1.5)
        p.t(137+gb*20, y, f'{gb:.2f} GB', 15, TRITON.ink, True, font=MONO)
    p.box(0, 151, 560, 36, TRITON.ink)
    p.t(15, 169, 'Streaming vs. eager', 16, '#fff', True, font=MONO)
    p.end(545, 169, 'Elapsed time change', 14, '#ffcd44')
    p.path('M419 197V273', TRITON.muted, 1.4)
    for i, (label, change) in enumerate([('CPU · first call', -35.3), ('CPU · full run', 7.3),
                                         ('910B · full run', 2.9)]):
        y = 207 + i*28
        c = petrol if change < 0 else red
        p.t(15, y, label, 14)
        p.box(419+min(0, change*5), y-7, abs(change*5), 14, c)
        p.t(419+change*5+(9 if change > 0 else -9), y, f'{change:+.1f}%'.replace('-', '−'),
            15, c, True, 'start' if change > 0 else 'end', MONO)
    p.save('migration-streaming')


def cache():
    forest, wine, brass = '#0b7257', '#992147', '#956512'
    table = rows('research-code/cache-aware-llm-scheduling/measurements/checkpoint-transfer.csv')
    p = Plot(CACHE, 305, 'First token after a cache miss',
             'Points show median first-token times in three trials. Whiskers span the observed minimum and maximum.')
    p.heading(23, 'Time to first token', 'Median and observed range', 20)
    for x, label, c, shape in [(76, 'Transfer + resume', forest, 'square'), (312, 'Recompute', wine, 'circle')]:
        p.marker(x, 56, c, shape, 4, CACHE.paper if shape == 'circle' else c)
        p.t(x+14, 56, label, 14, c, True)
    for tick in range(0, 2001, 500):
        y = 219 - tick*.07
        p.end(59, y, f'{tick:,}', 13, CACHE.muted)
        p.path(f'M70 {y:g}H533')
    p.t(16, 56, 'ms', 13, CACHE.muted)
    # Draw the measured series against actual prefix lengths, with a separate size row.
    xs = [98 + int(row['length']) * .0685 for row in table]

    def coords(key):
        return [(x, 219-70*float(row[key])) for x, row in zip(xs, table)]

    def line(points):
        return ' '.join(f'{x:g} {y:g}' for x, y in points)

    p.path('M'+line(coords('cold')+coords('fresh')[::-1])+'Z', 'none', 0, '#dfeee5')
    for key, c, shape in [('cold', wine, 'circle'), ('fresh', forest, 'square')]:
        series = coords(key)
        p.path('M'+line(series), c, 2.7, dash='8 4' if key == 'cold' else '')
        for (x, y), row in zip(series, table):
            lo, hi = (219-70*float(row[key+s]) for s in ('_min', '_max'))
            p.path(f'M{x:g} {lo:g}V{hi:g}m-4 0h8M{x-4:g} {lo:g}h8', c, 1.6)
            # At 512 tokens the two medians nearly coincide. Nest a square inside the ring.
            r = 7 if key == 'cold' and row['length'] == '512' else 4
            p.marker(x, y, c, shape, r, CACHE.paper if key == 'cold' else c)
            label_y = hi-12 if key == 'cold' else y+18
            p.box(x-21, label_y-7, 42, 14, CACHE.paper)
            p.mid(x, label_y, f'{float(row[key])*1000:,.0f}', 13, c, True)
    p.t(15, 253, 'Tokens', 14, CACHE.muted, True)
    p.rule(269)
    p.t(15, 286, 'Size (MiB)', 14, brass, True)
    for x, row in zip(xs, table):
        p.mid(x, 253, f"{int(row['length']):,}", 14, CACHE.muted)
        p.mid(x, 286, f"{int(row['bytes']) / 2**20:.1f}", 15, brass, True)
    p.save('cache-transfer')

    table = rows('research-code/cache-aware-llm-scheduling/measurements/checkpoint-serving.csv')
    p = Plot(CACHE, 270, 'Mooncake serving tradeoffs',
             'Dynamic placement reduces first-token latency. Throughput including setup drops in both windows.')
    p.heading(24, 'Change vs. prefix affinity', 'Two paired replays', 19)
    p.mid(430, 53, '0', 13, CACHE.muted)
    for i, (family, title) in enumerate([('conversation','Conversation'), ('toolagent','Tool & Agent')]):
        a, b = [[r for r in table if r['arm']==arm and r['family']==family] for arm in ('baseline','combined')]
        p.t(15, 55+i*110, title, 16, brass, True, font=SERIF)
        metrics = [('p95_ttft_s', 'P95 first token'), ('output_tokens_s', 'Tokens/s'),
                   ('output_tokens_s_including_setup', 'Tokens/s with setup')]
        p.path(f'M430 {68+i*110}v77', CACHE.muted, 1.2)
        for j, (key, label) in enumerate(metrics):
            value = mean(100*(float(v[key])/float(u[key] or u['output_tokens_s'])-1) for u, v in zip(a,b))
            x, y = 430 + value*8, 82+110*i+25*j
            better = (value < 0) == (j == 0)
            c = forest if better else wine
            p.t(15, y, label, 14, CACHE.muted)
            p.path(f'M192 {y}H459', CACHE.grid, 1, dash='2 3')
            p.path(f'M430 {y}H{x:g}', c, 3)
            p.marker(x, y, c, 'circle' if better else 'diamond', 4.5, c if better else CACHE.paper)
            p.end(545, y, f'{value:+.1f}%'.replace('-', '−'), 15, c, True)
    p.save('cache-serving')


def moe():
    base = 'artifacts/moe-branch-rounding/analysis/'
    trace = rows(base+'qwen-hot-dx-tasks.csv')
    indigo, copper, olive, slate = '#363395', '#ac400d', '#627216', '#545163'
    p = Plot(MOE, 267, 'Qwen3 input-gradient trace',
             'Times start at each lane’s first device task. The grouped trace is expanded below.')
    p.heading(22, '128 hot rows · input gradient', 'Device trace', 19)
    p.items.append('<defs><pattern id="slice" width="6" height="6" patternUnits="userSpaceOnUse">'
                   '<rect width="6" height="6" fill="#eeedf3"/>'
                   '<path d="M-1 1L1 -1 M0 6L6 0 M5 7L7 5" stroke="#555366" stroke-width="2"/>'
                   '</pattern></defs>')
    colors = dict(Slice='url(#slice)', GMM=indigo, Add='#282434', Pack=copper, Combine=olive)
    for x, name in [(15,'Slice'), (117,'GMM'), (225,'Add'), (315,'Pack'), (410,'Combine')]:
        p.box(x, 46, 14, 14, colors[name])
        p.t(x+21, 53, name, 15)
    for i, arm in enumerate(['B', 'C']):
        tasks = [r for r in trace if r['arm'] == arm]
        end = max(float(r['relative_start_us'])+float(r['duration_us']) for r in tasks)
        y = 89+44*i
        p.t(15, y, ('Separate', 'Grouped')[i], 16, MOE.ink, True)
        for row in tasks:
            x = 111 + float(row['relative_start_us'])*.235
            p.box(x, y-12, float(row['duration_us'])*.235, 24, colors[row['task']])
        p.t(122+end*.235, y, f'{end/1000:.3f} ms', 15, MOE.ink, True)
    p.path('M111 149L16 189M164 149L544 189', slate, 1.1, dash='5 3')
    p.mid(266, 177, 'Grouped lane enlarged', 15, slate)
    for r in tasks:
        x = 15+530*float(r['relative_start_us'])/end
        w = 530*float(r['duration_us'])/end
        p.box(x, 194, w, 27, colors[r['task']])
        p.mid(x+w/2, 207, r['task'], 16, 'white', True)
        p.mid(x+w/2, 241, f"{float(r['duration_us']):.1f} µs", 15, MOE.ink, True)
    p.save('moe-trace')

    p = Plot(MOE, 286, 'When does grouping pay off?',
             'At 32,768 rows, longer native matrix products outweigh the staging savings.')
    p.heading(22, 'Mixtral · block time saved', 'Pretrained router', 19)
    p.path('M176 47V140', slate, 1.25)
    for i, (label, value) in enumerate([('128', 28.58), ('8,192', 3.96), ('32,768', -1.20)]):
        y = 60+i*33
        c = olive if value > 0 else copper
        p.t(15, y, label+' rows', 16)
        p.box(176+min(0, value)*9.5, y-9, abs(value)*9.5, 18, c)
        p.t(186+max(0, value)*9.5, y, f'{value:+.2f}%'.replace('-', '−'), 16, c, True)
    p.path('M15 154H545', MOE.ink, 1.4)
    p.heading(178, 'Device work at 32,768 rows', 'Grouped − separate', 18)
    profile = rows(base+'profile.csv')
    a, b = [r for r in profile if r['case'] == '32768-text']
    staging = float(b['pack_ms'])+float(b['combine_ms'])-float(a['slice_ms'])
    native = float(b['gmm_ms'])-float(a['gmm_ms'])
    p.path('M230 199V267', slate, 1.25)
    for y, label, v, c in [(214, 'Input staging', staging, olive), (251, 'Native matmuls', native, copper)]:
        p.t(15, y, label, 16)
        p.box(230+min(0, v)*19, y-8, abs(v)*19, 16, c)
        p.t(240+max(0, v)*19, y, f'{v:+.2f} ms'.replace('-', '−'), 16, c, True)
    p.save('moe-crossover')

    p = Plot(MOE, 236, 'Actor updates across three matched sessions',
             'Percentage decrease in median actor update time with 95% paired bootstrap intervals.')
    p.heading(22, 'Actor update time saved', '95% paired bootstrap CI', 19)
    p.box(10, 43, 540, 37, '#f1f0fa')
    for k in range(6):
        x = 151+42*k
        p.path(f'M{x} 43V195', slate if k == 0 else MOE.grid)
        p.mid(x, 212, f'{k}%', 14, slate)
    estimates = [('Full patch', 4.49, 4.08, 4.80)]
    for r in rows(base+'actor.csv'):
        if r['layers'] == '24':
            estimates.append((f"dX only · {r['session'][-1]}",
                              *[float(r[k]) for k in ('savings_pct', 'low_pct', 'high_pct')]))
    for i, (name, v, lo, hi) in enumerate(estimates):
        y = 61+i*39
        c = indigo if i == 0 else olive
        p.t(15, y, name, 16, c, True)
        p.path(f'M{151+42*lo:g} {y}H{151+42*hi:g}', c, 2.5)
        for edge in (lo, hi):
            p.path(f'M{151+42*edge:g} {y-6}v12', c, 2)
        p.marker(151+42*v, y, c, 'diamond' if i == 0 else 'circle', 4.5)
        p.end(545, y, f'{v:.2f}%  [{lo:.2f}, {hi:.2f}]', 15, MOE.ink, True)
    p.save('moe-actor')


def updates():
    result = json.loads((ROOT/'research-code/online-weight-updates/qwen38-27b/results.json').read_text())
    cyan, raspberry = '#006b86', '#b21d59'
    p = Plot(WEIGHTS, 333, 'Matched policy update pauses',
             'Every session pair favors rank-local transfer on the same cards. Both panels share a time scale.')
    p.box(0, 0, 560, 47, WEIGHTS.ink)
    for x, label, c, shape in [(26, 'Bounded broadcast', '#51c8e6', 'circle'),
                                (303, 'Rank-local segments', '#ff82b2', 'diamond')]:
        p.marker(x, 24, c, shape, 5, WEIGHTS.ink if shape == 'circle' else c)
        p.t(x+15, 24, label, 15, '#fff', True)
    p.t(15, 73, 'Time (s)', 14, WEIGHTS.muted, True)
    p.t(15, 311, 'Pair', 14, WEIGHTS.muted, True)
    for i in range(6):
        y = 105+i*36
        p.end(47, y, f'{2.4-.3*i:.1f}', 14, WEIGHTS.muted)
        p.path(f'M56 {y}H318M341 {y}H545')
    p.path('M330 60V323', WEIGHTS.grid, 1.5, dash='3 4')
    for tp, x0, x1 in [(2, 56, 318), (4, 341, 545)]:
        group = result['performance'][f'tp{tp}-128']
        pct = group['aggregate']['pause_reduction_pct']['median']
        p.mid((x0+x1)/2, 73, f'TP{tp} · {pct:.1f}% shorter', 16, WEIGHTS.ink, True)
        for i, pair in enumerate(group['pairs']):
            x = x0+(i+.5)*(x1-x0)/len(group['pairs'])
            a, b = [pair[k]['pause_ms']/1000 for k in ('baseline', 'optimized')]
            y1, y2 = [105+(2.4-t)*120 for t in (a, b)]
            p.path(f'M{x:g} {y1:g}V{y2:g}', '#777f97', 2.4)
            p.marker(x, y1, cyan, 'circle', 5, 'white')
            p.marker(x, y2, raspberry, 'diamond', 5)
            p.box(x-23, y1-25, 46, 16, 'white')
            p.box(x-23, y2+10, 46, 16, 'white')
            p.mid(x, y1-17, f'{a:.3f}', 14, cyan, True)
            p.mid(x, y2+18, f'{b:.3f}', 14, raspberry, True)
            p.mid(x, 311, pair['pair'].upper(), 15, WEIGHTS.ink, True)
    p.save('updates-pairs')

    frontier = result['capacity']['tp1_frontier']
    p = Plot(WEIGHTS, 195, 'Cache capacity during a policy switch',
             'An in-place load lowers transient memory. The largest passing workload holds 14,677 more tokens.')
    p.heading(23, 'TP1 · memory during a switch', 'Largest passing workload')
    p.box(0, 47, 560, 34, WEIGHTS.ink)
    p.mid(110, 64, 'Extra memory (MiB)', 14, 'white', True)
    p.mid(280, 64, 'Loader', 14, '#f8b858', True)
    p.mid(450, 64, 'Cache tokens', 14, 'white', True)
    p.path('M216 90V182M344 90V182', WEIGHTS.muted, 1.2)
    for y, name, mem, key, c in [(112, 'Native', 2435, 'native', cyan),
                                  (158, 'Streaming', 67.4, 'stream', raspberry)]:
        tokens = frontier[key]['highest_passing']['tokens']
        p.box(216-139*mem/2435, y-10, 139*mem/2435, 20, c)
        p.end(207-139*mem/2435, y, f'{mem:,}', 15, c, True)
        p.mid(280, y, name, 15, WEIGHTS.ink, True)
        p.box(344, y-10, 130*tokens/54954, 20, c)
        p.t(353+130*tokens/54954, y, f'{tokens:,}', 15, c, True)
    p.save('updates-capacity')


def adam():
    # Gxj230958/numa-optimizer-offload/results/cpu_adam_comparison/summary.json
    steel, brick, moss = '#345d81', '#a13427', '#576211'
    data = [(729.218, 636.851, 574.311, 483.665), (720.792, 626.290, 569.253, 470.199),
            (723.128, 625.298, 571.126, 473.570)]
    p = Plot(ADAM, 378, 'DeepSpeed CPU Adam paired medians',
             'Squares show optimizer medians and circles show complete steps. A filled marker indicates GIL release.')
    p.heading(22, 'Median duration (ms)', 'Qwen3-0.6B · 4 workers')
    for x, shape, c, label in [(21, 'square', steel, 'Optimizer'), (147, 'circle', brick, 'Step')]:
        p.marker(x, 54, c, shape, 4)
        p.t(x+14, 54, label, 14, c, True)
    for x, label, release in [(241, 'GIL released', True), (427, 'GIL held', False)]:
        p.marker(x, 54, ADAM.ink, 'circle', 5, ADAM.ink if release else ADAM.paper)
        p.t(x+13, 54, label, 14)
    p.t(15, 83, 'Seed', 14, ADAM.muted)
    for t in range(450, 751, 50):
        x = 79+(t-450)*1.49
        p.path(f'M{x:g} 97V242', ADAM.grid, 1.2, dash='2 4')
        p.mid(x, 83, t, 14, ADAM.muted)
    for i, (a, b, c, d) in enumerate(data):
        y = 130+51*i
        p.t(15, y-7, 700+i, 15, ADAM.ink, True)
        for lo, hi, color, shape in [(d, c, steel, 'square'), (b, a, brick, 'circle')]:
            x1, x2 = [79+(t-450)*1.49 for t in (lo, hi)]
            p.path(f'M{x1:g} {y}H{x2:g}', color, 2.5)
            p.marker(x1, y, color, shape, 5)
            p.marker(x2, y, color, shape, 5, ADAM.paper)
            for x, v in [(x1, lo), (x2, hi)]:
                p.box(x-23, y-27, 46, 17, ADAM.paper)
                p.mid(x, y-18, f'{v:.1f}', 14, color, True)
    p.path('M15 252H545', ADAM.ink, 1.5)
    p.box(15, 255, 530, 27, '#e9e8de')
    for x, label in [(39, 'Seed'), (177, 'Optimizer saved'), (351, 'Step saved'), (490, 'Speedup')]:
        p.mid(x, 268, label, 14, ADAM.muted, True)
    for i, (a, b, c, d) in enumerate(data):
        y = 299+i*27
        p.mid(39, y, 700+i, 14)
        p.mid(177, y, f'{c-d:.1f} ms', 15, steel)
        p.mid(351, y, f'{a-b:.1f} ms', 15, brick)
        p.mid(490, y, f'{a/b:.3f}×', 15, moss, True)
    p.save('adam-pairs')


def kmeans():
    # Gxj230958/ascend-flash-kmeans/research/REPORT.md, complete iterations and Wan features.
    iris, rose, meadow, ochre = '#4f57ca', '#c52753', '#00764b', '#96590a'
    p = Plot(KMEANS, 294, 'Five Lloyd iterations on Gaussian mixtures',
             'Time stays near 274 ms across the three skew levels. The two FP16 baselines respond differently.')
    p.heading(22, 'Five iterations · mean time (ms)', 'Dominant source probability')
    p.box(75, 192, 470, 47, '#e8f5e6', 7)
    for tick in [0, 500, 1000, 1500]:
        y = 249-tick*.12
        p.end(61, y, f'{tick:,}', 13, KMEANS.muted)
        p.path(f'M74 {y:g}H376')
    for x, name in zip((83, 238, 362), ('Uniform', '50%', '90%')):
        p.mid(x, 272, name, 14, KMEANS.ink, True)
    series = [('Small blocks', [755.29, 1042.47, 1444.44], rose, 'triangle', '8 4'),
              ('Tuned FP16', [747.11, 752.54, 768.59], iris, 'circle', '3 3'),
              ('Streaming', [274.26, 274.40, 274.67], meadow, 'square', '')]
    for name, data, c, shape, dash in series:
        points = list(zip([83, 238, 362], [249-v*.12 for v in data]))
        p.path('M'+' '.join(f'{x} {y:g}' for x, y in points), c, 2.8, dash=dash)
        for i, (x, y) in enumerate(points):
            # The two FP16 means differ by less than one plotting pixel at zero skew.
            r = 10 if i == 0 and shape == 'triangle' else 5
            p.marker(x, y, c, shape, r, 'white' if shape == 'triangle' else c)
        p.t(389, y-9, name, 15, c, True)
        p.t(389, y+11, f'{data[-1]:,.2f} ms', 14, KMEANS.muted)
    p.save('kmeans-skew')

    p = Plot(KMEANS, 304, 'Wan2.1 query features',
             'Ten iterations on 27 feature tensors under three seeds. Markers show means and whiskers span 81 timings.')
    p.heading(24, 'Wan2.1 · ten iterations', '27 tensors × 3 seeds')
    p.mid(259, 58, 'Mean and range (ms)', 15, KMEANS.ink, True)
    p.mid(462, 58, 'Peak (MiB)', 15, KMEANS.ink, True)
    p.box(8, 182, 544, 48, '#e8f5e6', 8)
    for t in (30, 50, 70, 90):
        x = 152+(t-30)*1.95
        p.path(f'M{x:g} 78V270', KMEANS.grid, 1.2, dash='3 3')
        p.mid(x, 285, t, 13, KMEANS.muted)
    data = [('PyTorch FP16', 65.33, 64.59, 67.72, 164.11, iris, 'circle'),
            ('PyTorch FP32', 79.10, 78.37, 83.23, 164.11, rose, 'triangle'),
            ('One stripe', 36.08, 35.86, 37.63, 40.95, meadow, 'square'),
            ('Eight stripes', 36.21, 35.88, 39.52, 54.16, ochre, 'diamond')]
    for i, (name, t, lo, hi, mem, c, shape) in enumerate(data):
        y = 96+i*55
        p.t(15, y, name, 15, c, True)
        x1, xm, x2 = [152+(value-30)*1.95 for value in (lo, t, hi)]
        p.path(f'M{x1:g} {y-10}v20m0 -10H{x2:g}m0 -10v20', KMEANS.ink, 1.3)
        p.marker(xm, y, c, shape, 4.5)
        p.end(369, y-9, f'{t:.2f}', 15, KMEANS.ink, True)
        p.end(369, y+11, f'{lo:.2f}–{hi:.2f}', 13, KMEANS.muted)
        p.box(387, y-7, 95*mem/164.11, 14, c, 3)
        p.end(545, y, f'{mem:.2f}', 14, KMEANS.ink, True)
    p.save('kmeans-wan')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    migration()
    cache()
    moe()
    updates()
    adam()
    kmeans()
