---
title: "Layout-Aware MoE Training with Grouped Input Gradients"
layout: "study"
weight: 4
summary: "One grouped matrix multiplication preserves separate BF16 rounding for the gate and up branches. Against a matched baseline on Ascend 910B, grouping reduced Qwen3 block time by 7.95–37.20% and eight-NPU actor update time by 2.05–2.26%. On a pretrained Mixtral layer, grouping was 1.20% slower at 32,768 input rows."
cover: "/covers/layout-aware-moe-training.svg"
coverAlt: "One grouped matrix multiplication computes gate and up products separately. Each rounds to BF16 before addition to form the input gradient dX."
code: "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/artifacts/moe-branch-rounding"
codeLabel: "GitHub"
report: "/papers/moe-branch-rounding/"
---

A gated expert sends each token through two projections, gate and up. In the backward pass, preparing their inputs can take longer than either matrix multiplication. On Ascend 910B, computing both products with one native call reduced **complete Qwen3 expert-block time by 7.95–37.20%** with routing, the forward pass and weight-gradient computation held fixed. The same change saved **2.05–2.26% per fixed-batch training update** across three eight-NPU sessions.

## Preserving both BF16 rounding points {#grouped-matrix-multiplication-with-per-branch-bf16-rounding}

{{< study-figure "moe-groups" "Two experts with three and one rows become four groups of sizes three, three, one and one. Each branch writes BF16 before the pair is added." >}}**Two experts, four internal groups.** Gate and up gradients use distinct weight views in the same native call. The router still sees two experts.{{< /study-figure >}}

The original schedule writes the gate and up products in BF16 before adding them to form the input gradient (dX). A single wider dot product could round at a different point. The grouped schedule assigns two internal compute groups to each expert, one per branch. A packing kernel places its gate rows immediately before its up rows, and a weight view exposes the same order without a copy. The native call writes both BF16 products. A small combine kernel widens them for addition and writes dX in BF16.

```python
branch_weight = (
    weight.transpose(1, 2)
    .view(2 * e, i, h)
)
branches = torch_npu.npu_grouped_matmul(
    [packed], [branch_weight],
    bias=None, group_list=groups,
    split_item=2, group_type=0,
    group_list_type=1,
)[0]
```

## Where the block saves time {#expert-block-latency-against-a-matched-baseline}

The full layout patch also packs the forward projection and writes weight gradients in the parameter’s physical layout. Against the split reference in verl, that patch reduced block time by **67.89%** (geometric mean across 16 Qwen3 cases). The matched baseline and the grouped schedule share the same routing, forward pass and weight-gradient computation. Only the dX schedule differs. Each timing in Table 1 covers the entire forward and backward pass.

**Table 1. Qwen3 block time with only the dX schedule changed.** Times are medians in milliseconds from 100 balanced timing pairs after 30 warmups per arm. “Hot” sends tokens to a fixed set of experts.

| Rows · routing | Separate | Grouped | Saved |
|:---|---:|---:|---:|
| 128 · uniform | 4.556 | 3.466 | 23.94% |
| 128 · hot | 3.098 | 1.946 | 37.20% |
| 8,192 · uniform | 15.457 | 14.229 | 7.95% |
| 8,192 · hot | 13.565 | 12.357 | 8.91% |

{{< study-figure "moe-trace" "The input-gradient trace shrinks from 1.436 to 0.224 ms. The grouped lane expands into pack, matmul and combine." >}}**Slicing dominates the original input-gradient trace.** Four slices took 1.351 ms. Packing and combining took 0.162 ms together. Each lane starts at its first task. Table 1 measures whole blocks without profiling.{{< /study-figure >}}

## When grouping becomes slower {#sensitivity-to-routing-concentration-and-input-size}

On a pretrained Mixtral layer with its learned router, grouping saved **28.58%** at 128 text rows and **3.96%** at 8,192, then ran **1.20% slower** at 32,768. These workloads contain 1, 64 and 256 independent 128-token windows. The longer input exposed a tradeoff between preparing operands and executing native matrix products.

{{< study-figure "moe-crossover" "Mixtral time savings fall from 28.58% to −1.20%. At 32,768 rows, staging saves 1.43 ms but native matmuls add 10.62 ms." >}}**The benefit reverses at 32,768 rows.** The top panel reports unprofiled block medians. The bottom panel sums device-task durations in two operation families from a separate trace.{{< /study-figure >}}

A narrow eight-expert control exposed a different cost. Concentrating the same 32,768 rows on a fixed subset of experts increased packing and combining from **0.53 to 1.27 ms**. Slicing took about 0.26 ms under both routing patterns. [Device traces](https://github.com/Gxj230958/Gxj230958.github.io/blob/main/artifacts/moe-branch-rounding/analysis/profile.csv)

## Distributed actor updates {#distributed-actor-update-latency}

The 48-layer Qwen3 experiment tested the entire layout patch on 16 NPUs. The 24-layer experiment changed only dX on eight NPUs. Each fixed-batch PPO session restored a common training state and measured the slowest rank across 40 balanced pairs. In the matched experiment, every rank produced identical checked gradients, parameter updates and Adam moments.

{{< study-figure "moe-actor" "The full patch saves 4.49%. Changing dX alone saves 2.26%, 2.07% and 2.05% across three sessions." >}}**The matched runs isolate dX.** Whiskers show 95% paired bootstrap intervals. The full patch also changes the forward and weight-gradient layouts and uses a larger model.{{< /study-figure >}}

The full-patch median fell from **32.730 to 31.259 s**. In the three dX-only sessions, the respective medians went from 3.110 to 3.040 s, 3.106 to 3.042 s and 3.106 to 3.042 s.

In session 2, median update time fell while p95 latency rose from 3.151 to 3.374 s. The timing experiments used synthetic advantages and cover the actor update. Rollout throughput lies outside the measurement.

### Training quality under native execution

Longer runs enabled both the expert change and a communication hook. After 200 full-model updates across three seeds, the largest one-sided 95% upper bound on the final increase in negative log-likelihood across three evaluation splits was 0.001080 nats/token, below the prespecified 0.005 limit. In separate strict full-model checks under the native runtime, 91 normalization gradients and two parameter updates exceeded their tolerances.

## When one faster rank helps the collective {#effect-of-rank-arrival-order-on-collective-completion-time}

In a separate 16-NPU experiment, only rank 0 fused the cast and divide that prepare a gradient bucket for reduction. A controlled 50 ms release offset made rank 0 arrive first or last. Both regimes saved about 3.8 ms of local work. The collective finished earlier only when rank 0 arrived last.

**Table 2. Median paired time saved, in milliseconds.** Each arrival regime used 100 pairs. Brackets give 95% bootstrap intervals for completion savings.

| Rank 0 arrives | Preparation saved | Completion saved [95% CI] |
|:---|---:|---:|
| First | 3.809 | −0.004 [−0.027, 0.030] |
| Last | 3.801 | 3.783 [3.745, 3.828] |
