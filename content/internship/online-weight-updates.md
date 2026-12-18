---
title: "Rank-Local Online Weight Updates on Ascend"
summary: "Rank-local transfer uses vLLM’s load plan to route weight segments to the inference ranks that own them. For Qwen3.8-27B on four Ascend 910B2C inference devices, this reduced the payload per receiver from 50.96 to 12.83 GiB and shortened the steady-state update pause by 34.7%."
weight: 5
url: "/research/online-weight-updates/"
cover: "/covers/rank-local-updates.svg"
coverAlt: "Rank 1 receives 5 MiB of Q, 5 MiB of K and 15 MiB of V from a 100 MiB projection. Across the full TP4 model each rank receives 12.83 GiB instead of 50.96 GiB."
code: "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/research-code/online-weight-updates"
pr: "https://github.com/vllm-project/vllm-ascend/pull/21288"
report: "/projects/online-weight-updates/report.pdf"
layout: "study"
---

An online rollout stalls while its inference workers install the next policy. With Qwen3.8-27B, a full update carries 50.96 GiB. A four-way tensor-parallel worker owns only part of most large weights, yet a broadcast sends it every byte. Routing each segment into its owner's live weight cut receiver payload to **12.83 GiB** and shortened the median paired pause by **34.7%** across three same-device comparisons.

## Mapping weights to their owners {#rank-local-weight-placement}

{{< study-figure "updates-routing" "Rank 1 takes 5 MiB of Q, 5 MiB of K and 15 MiB of V from three parts of a 100 MiB tensor." >}}**Three disjoint intervals feed one live parameter.** In the first Gated DeltaNet layer, rank 1 owns [5, 10), [25, 30) and [55, 70) MiB. The full-model total includes 0.125 GiB of shared broadcast per rank. [Original PDF](/projects/online-weight-updates/figures/gdn-route.pdf){{< /study-figure >}}

Bounded HCCL transport in vLLM-Ascend splits a large weight across multiple messages. Reassembling the entire weight at the receiver can still exhaust device memory. [vLLM-Ascend PR #21288](https://github.com/vllm-project/vllm-ascend/pull/21288)

The receiver uses vLLM’s load plan to identify the rank that owns each fragment and its destination within a live model parameter. Contiguous row ranges transfer directly into place. The sender packs column shards on the transfer stream. For fused projections, several disjoint row ranges can belong to the same rank.

## Measuring the pause on the same devices {#tensor-parallel-update-latency}

Each pair below compares bounded, in-place full broadcast with rank-local transfer on the same physical cards. Both use eager execution, two 128 MiB receive slots and a fresh worker for each strategy. Pausing, transferring and resuming are all timed.

{{< study-figure "updates-pairs" "All four TP2 pairs and all three TP4 pairs show shorter median pauses under rank-local transfer." >}}**The pause fell in every pair.** Markers show six-update medians after two warmups. The percentage for each TP degree is the median paired reduction. Both panels use the same time scale. [Original PDF](/projects/online-weight-updates/figures/paired-pauses.pdf){{< /study-figure >}}

## Cache capacity during a weight update {#kv-cache-capacity-during-weight-updates}

On one inference card, streaming a full policy through a single 64 MiB slot reduced the extra allocation during the update from **2,435 to 67.4 MiB**. This freed 43 hybrid-cache blocks, or **14,677 additional tokens (+36.44%)**. Each successful endpoint completed both policy switches again in a new worker.

{{< study-figure "updates-capacity" "Streaming reduces extra memory from 2,435 to 67.4 MiB. The largest passing cache grows from 40,277 to 54,954 tokens." >}}**One 64 MiB slot frees 43 cache blocks.** The first failing reservations were 40,618 tokens for native loading and 55,296 for streaming.{{< /study-figure >}}

The native path ran out of memory when allocating a whole vocabulary matrix. Streaming reached its limit when creating the update communicator. Capacities are vLLM's aggregate hybrid-cache reservations. The generation tests used a 2,048-token per-request limit.

## End-to-end rollout throughput

Every batch includes a full weight update and sixteen concurrent 512-token prompts, each generating 128 tokens. With ACL Graph decode enabled on both sides, changing only the transfer increased throughput **5.71%**. Enabling graph decode and rank-local transfer together also accelerated generation.

| TP2 comparison | Baseline (tok/s) | Rank-local (tok/s) |
|:---|---:|---:|
| Graph broadcast → graph rank-local | 224.80 | **237.64** (+5.71%) |
| Eager broadcast first → graph rank-local | 125.87 | **237.64** (+88.80%) |
| Graph rank-local first → eager broadcast¹ | 147.74 | **238.84** (+61.67%) |

¹ Columns identify the strategies regardless of run order. Each percentage is the gain over the baseline in that row. Median complete batch time fell from **12.96 to 8.62 s** and **13.25 to 8.57 s** in the two orders. One eager batch took 26.36 s. All batches contribute to the rates above. The first two rows share the same graph rank-local session.

The 27B experiment alternates the local BF16 checkpoint and a second version with shifted output-head rows. Every switch transmits all **1,184 active language and vision tensors**. On TP2 and TP4 the restored parameters matched independent cold loads byte for byte at unchanged addresses. Fixed text prompts reproduced both versions' greedy tokens and selected-token log probabilities.
