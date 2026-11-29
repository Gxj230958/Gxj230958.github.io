---
title: "Rank-Local Online Weight Updates on Ascend"
summary: "I used vLLM’s load plan to send each inference rank the rows it owns during a full policy update. On Qwen3.8-27B with four Ascend 910B2C inference ranks, traffic per receiver fell from 50.96 to 12.83 GiB and the steady-state update pause shortened by 34.7%."
weight: -2
cover: "/covers/online-weight-updates.svg?v=3"
coverAlt: "Three disjoint regions of a fused projection supply four inference ranks. In Qwen3.8-27B TP4, each rank receives 12.83 GiB per policy update versus 50.96 GiB with broadcast."
code: "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/research-code/online-weight-updates"
codeLabel: "Study code on GitHub"
pr: "https://github.com/vllm-project/vllm-ascend/pull/21288"
report: "/projects/online-weight-updates/report.pdf"
artifact: "/projects/online-weight-updates/study.zip"
layout: "online-weight-updates"
---

**An online rollout stalls while its inference workers install the next policy.** With Qwen3.8-27B, a full update carries 50.96 GiB. A four-way tensor-parallel worker owns only part of most large weights, yet a broadcast sends it every byte. Routing each segment into its owner's live weight cut receiver payload to **12.83 GiB** and shortened the median paired pause by **34.7%** across three same-device comparisons.

## From a bounded message to its final address

My [vLLM-Ascend contribution](https://github.com/vllm-project/vllm-ascend/pull/21288) lets a single large weight span multiple bounded HCCL messages. The receiver can still exhaust memory reassembling that weight. I used vLLM's load plan to identify its final storage and write fragments there in place. The same plan reveals which tensor-parallel rank owns each fragment. Contiguous rows travel directly, columns are packed on the sending stream, and fused projections can contribute several separate row ranges to one rank.

{{< rank-local-figure name="gdn-route" alt="In the first Gated DeltaNet layer, rank 1 receives three highlighted intervals from different parts of a 100 MiB QKV projection. The intervals occupy 25 MiB in its live parameter." caption="**Figure 1. Following one rank through a fused weight.** Rank 1 owns source intervals [5, 10), [25, 30) and [55, 70) MiB. The sender routes each to its matching destination. Across the full model, 0.125 GiB per receiver still uses common broadcast." >}}

## How much shorter is the update?

Each pair below compares bounded, in-place full broadcast with rank-local transfer on the same physical cards. Both use eager execution, two 128 MiB receive slots and a fresh worker for each strategy. Pausing, transferring and resuming are all timed.

{{< rank-local-figure name="paired-pauses" alt="All four TP2 pairs and all three TP4 pairs have a shorter pause with rank-local transfer. The median paired reductions are 22.6 and 34.7 percent." caption="**Figure 2. Every matched session on Qwen3.8-27B.** Each marker is a median of six updates after two warm-ups. Each line joins one pair. The panels share a seconds scale. TP2 moves from about 2.24 to 1.74 s and TP4 from 1.55 to 1.01 s. First-use setup is reported separately in the PDF." >}}

## How much cache survives an update?

On one inference card, streaming a full policy through a single 64 MiB slot reduced the extra allocation during the update from **2,435 to 67.4 MiB**. This freed 43 hybrid-cache blocks, or **14,677 additional tokens (+36.44%)**. Each successful endpoint completed both policy switches again in a new worker.

| TP1 receiver | Largest pass (tokens) | Next block (OOM) |
|:---|---:|---:|
| Native per-weight load | 40,277 | 40,618 |
| In-place streaming | **54,954** | 55,296 |

The native path ran out of memory when allocating a whole vocabulary matrix. Streaming reached its limit when creating the update communicator. Capacities are vLLM's aggregate hybrid-cache reservations. The generation tests used a 2,048-token per-request limit.

## Where does rollout throughput improve?

Every batch includes a full weight update and sixteen concurrent 512-token prompts, each generating 128 tokens. With ACL Graph decode enabled on both sides, changing only the transfer increased throughput **5.71%**. Enabling graph decode and rank-local transfer together also accelerated generation.

| TP2 comparison | Baseline (tok/s) | Rank-local (tok/s) |
|:---|---:|---:|
| Graph broadcast → graph rank-local | 224.80 | **237.64** |
| Eager broadcast first → graph rank-local | 125.87 | **237.64** |
| Graph rank-local first → eager broadcast¹ | 147.74 | **238.84** |

¹ Columns identify the strategies regardless of run order. Median complete batch time fell from **12.96 to 8.62 s** and **13.25 to 8.57 s** in the two orders. One eager batch took 26.36 s. All batches contribute to the rates above. The first two rows share the same graph rank-local session.

The 27B experiment alternates the local BF16 checkpoint and a second version with shifted output-head rows. Every switch transmits all **1,184 active language and vision tensors**. On TP2 and TP4 the restored parameters matched independent cold loads byte for byte at unchanged addresses. Fixed text prompts reproduced both versions' greedy tokens and selected-token log probabilities.

## What the 7B experiments established

On Qwen2.5-7B, bypassing receiver staging reduced measured copy activity from roughly **31 to 4 ms**, yet the single-rank pause stayed near **870 ms**. Copies already overlapped HCCL. That finding motivated routing bytes by ownership. Two-rank routing then shortened the 7B pause by **22.8%** over five paired sessions. Switching between the public 7B Base and Instruct checkpoints also verified the update on two independently released policies. [Qwen2.5-7B supplementary report (PDF)](/projects/online-weight-updates/qwen25-7b-report.pdf)
