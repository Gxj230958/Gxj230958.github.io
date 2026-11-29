---
title: "Rank-Local Online Weight Updates on Ascend"
summary: "Rank-local transfer uses vLLM’s load plan to route weight segments to the inference ranks that own them. For Qwen3.8-27B on four Ascend 910B2C inference devices, this reduced the payload per receiver from 50.96 to 12.83 GiB and shortened the steady-state update pause by 34.7%."
weight: 5
url: "/research/online-weight-updates/"
cover: "/covers/online-weight-updates.svg?v=3"
coverAlt: "Three disjoint regions of a fused projection supply four inference ranks. In Qwen3.8-27B TP4, each rank receives 12.83 GiB per policy update versus 50.96 GiB with broadcast."
code: "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/research-code/online-weight-updates"
pr: "https://github.com/vllm-project/vllm-ascend/pull/21288"
report: "/projects/online-weight-updates/report.pdf"
layout: "online-weight-updates"
---

**An online rollout stalls while its inference workers install the next policy.** With Qwen3.8-27B, a full update carries 50.96 GiB. A four-way tensor-parallel worker owns only part of most large weights, yet a broadcast sends it every byte. Routing each segment into its owner's live weight cut receiver payload to **12.83 GiB** and shortened the median paired pause by **34.7%** across three same-device comparisons.

## Rank-Local Weight Placement

Bounded HCCL transport in vLLM-Ascend splits a large weight across multiple messages. Reassembling the entire weight at the receiver can still exhaust device memory. [vLLM-Ascend PR #21288](https://github.com/vllm-project/vllm-ascend/pull/21288)

The receiver uses vLLM’s load plan to identify the rank that owns each fragment and its destination within a live model parameter. Contiguous row ranges transfer directly into place. The sender packs column shards on the transfer stream. For fused projections, several disjoint row ranges can belong to the same rank.

{{< rank-local-figure name="gdn-route" alt="In the first Gated DeltaNet layer, rank 1 receives three highlighted intervals from different parts of a 100 MiB QKV projection. The intervals occupy 25 MiB in its live parameter." caption="**Figure 1. Rank-local segments in a fused QKV projection.** Rank 1 owns source intervals [5, 10), [25, 30) and [55, 70) MiB. The sender routes each to its matching destination. Across the full model, 0.125 GiB per receiver still uses common broadcast." >}}

## Tensor-Parallel Update Latency

Each pair below compares bounded, in-place full broadcast with rank-local transfer on the same physical cards. Both use eager execution, two 128 MiB receive slots and a fresh worker for each strategy. Pausing, transferring and resuming are all timed.

{{< rank-local-figure name="paired-pauses" alt="Grouped bars show shorter median update pauses with rank-local segments in every session pair. TP2 falls by 22.6% and TP4 by 34.7% across pairs." caption="**Figure 2. Update pause by transport on Qwen3.8-27B.** Each pair of bars compares six-update medians on the same devices after two warm-ups. Both panels start at zero. The median paired reduction is 22.6% for TP2 (about 2.24 to 1.74 s) and 34.7% for TP4 (1.55 to 1.01 s)." >}}

## KV Cache Capacity During Weight Updates

On one inference card, streaming a full policy through a single 64 MiB slot reduced the extra allocation during the update from **2,435 to 67.4 MiB**. This freed 43 hybrid-cache blocks, or **14,677 additional tokens (+36.44%)**. Each successful endpoint completed both policy switches again in a new worker.

| TP1 receiver | Largest pass (tokens) | Next block (OOM) |
|:---|---:|---:|
| Native per-weight load | 40,277 | 40,618 |
| In-place streaming | **54,954** | 55,296 |

The native path ran out of memory when allocating a whole vocabulary matrix. Streaming reached its limit when creating the update communicator. Capacities are vLLM's aggregate hybrid-cache reservations. The generation tests used a 2,048-token per-request limit.

## End-to-End Rollout Throughput

Every batch includes a full weight update and sixteen concurrent 512-token prompts, each generating 128 tokens. With ACL Graph decode enabled on both sides, changing only the transfer increased throughput **5.71%**. Enabling graph decode and rank-local transfer together also accelerated generation.

| TP2 comparison | Baseline (tok/s) | Rank-local (tok/s) |
|:---|---:|---:|
| Graph broadcast → graph rank-local | 224.80 | **237.64** (+5.71%) |
| Eager broadcast first → graph rank-local | 125.87 | **237.64** (+88.80%) |
| Graph rank-local first → eager broadcast¹ | 147.74 | **238.84** (+61.67%) |

¹ Columns identify the strategies regardless of run order. Each percentage is the gain over the baseline in that row. Median complete batch time fell from **12.96 to 8.62 s** and **13.25 to 8.57 s** in the two orders. One eager batch took 26.36 s. All batches contribute to the rates above. The first two rows share the same graph rank-local session.

The 27B experiment alternates the local BF16 checkpoint and a second version with shifted output-head rows. Every switch transmits all **1,184 active language and vision tensors**. On TP2 and TP4 the restored parameters matched independent cold loads byte for byte at unchanged addresses. Fixed text prompts reproduced both versions' greedy tokens and selected-token log probabilities.
