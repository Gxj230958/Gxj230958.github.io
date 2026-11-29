---
title: "Cache-Aware Fair Scheduling for LLM Serving on Ascend NPU"
summary: "A cache-aware router can reuse a local prefix, import attention and recurrent state from another replica, or recompute the prefix. On 16 Ascend 910B2C NPUs serving Qwen3.8-27B, the policy reduced P95 time to first token by 27.5% on a Mooncake Conversation window and 7.8% on a Tool & Agent window."
weight: 3
layout: "checkpoint-study"
aliases: ["/research/cache-aware-llm-scheduling/"]
cover: "/projects/cache-aware-llm-scheduling/figures/cover.svg"
coverAlt: "Rank-matched checkpoint transfer between two Qwen3.8-27B replicas. At a 6,144-token prefix, cold execution took 1,844 ms to the first token and copy plus resume took 324 ms."
code: "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/research-code/cache-aware-llm-scheduling"
report: "/projects/cache-aware-llm-scheduling/hybrid-checkpoints.pdf"
---

When a request reaches a replica without its prompt prefix, vLLM Ascend can recover the prefix from another replica. On Qwen3.8-27B, recomputing a **6,144-token prefix** took **1,844 ms** to the first token. Exporting an existing checkpoint, importing it on the destination replica and generating the first token took **324 ms**.

## Hybrid Prefix Checkpoints

Qwen3.8-27B interleaves attention with Gated DeltaNet layers. At a given prefix boundary, a checkpoint holds the attention keys and values for every token up to that boundary and the terminal convolution and DeltaNet states. Each tensor-parallel rank copies its shard through host shared memory to the corresponding destination rank, which restores the state into pages owned by the new request.

{{< figure src="/projects/cache-aware-llm-scheduling/figures/mechanism.svg" link="/projects/cache-aware-llm-scheduling/figures/mechanism.svg" alt="The keys and values for all prefix tokens join the terminal DeltaNet and convolution states. Shards from source ranks 0 and 1 pass through host memory to matching target ranks." caption="Each replica spans two NPUs (TP2). Separate transfers preserve the tensor-parallel layout." >}}

## Transfer Cost and Numerical Equivalence

The router uses measured transfer and compute costs together with outstanding work at each replica to choose among local reuse, import and recomputation. At 512 tokens, the checkpoint occupied **178.8 MiB** across both ranks, and transferring it saved **19 ms** over recomputation. At 6,144 tokens, transferring **530.8 MiB** saved **1.52 s**. At three tested prefix lengths, all **248,320** first-step logits matched direct execution bit for bit with the same batch size and prefill split.

{{< figure src="/projects/cache-aware-llm-scheduling/figures/transfer.svg" link="/projects/cache-aware-llm-scheduling/figures/transfer.svg" alt="At 512, 1,536, 3,072 and 6,144 tokens, recomputation took 228, 575, 993 and 1,844 ms. Export, import and resume took 209, 233, 265 and 324 ms." caption="The transfer clock starts with a checkpoint already on the source replica and includes export, import and generation of the first token. Each point is the median of three paired measurements on four NPUs." >}}

## End-to-End Serving Performance

Each Mooncake trace family contributed one validation window with eight warm-up requests and 32 measured requests. Each window was replayed twice, with the policy order reversed on the second run. All policies used the same BF16 weights, eight TP2 replicas and equal checkpoint memory reservations. Relative to native first-come, first-served scheduling with prefix-affinity routing, dynamic placement and routing reduced P95 time to first token from **10.34 to 7.49 s** on Conversation and from **6.75 to 6.23 s** on Tool & Agent.

{{< figure src="/projects/cache-aware-llm-scheduling/figures/serving.svg" link="/projects/cache-aware-llm-scheduling/figures/serving.svg" alt="Conversation and Tool and Agent P95 first-token latency fell by 27.5% and 7.8%. Output throughput changed by minus 3.2% and plus 1.6%. Including setup, throughput fell by 3.7% in both." caption="Each value is the mean paired percentage change. Lower is better for latency, higher for throughput. ¹ Output tokens per second including checkpoint preparation." >}}

Dynamic placement and routing avoided **16,384** query tokens of model work on Conversation and **19,456** on Tool & Agent. Once checkpoint preparation was included, output throughput fell **3.7%** on both windows. Long responses could still determine when a burst finished. In one 72.0-second Conversation baseline replay, a single replica spent the final 33.8 seconds finishing a 2,000-token reply.

Across 16 turns from eight SWE-smith tasks, no request reused a selected warm checkpoint. Native and dynamic serving delivered **187.80** and **187.69** output tokens/s, respectively. The paired Mooncake replays establish effects within the two measured windows. Performance across independent windows remains unmeasured.

## Tenant Service Fairness

On Qwen3-4B, the scheduler apportioned shared batch costs according to each tenant’s executed prefill and decode work and accounted separately for replay after eviction. Across eight paired seeds, the maximum service gap between backlogged tenants was **13.4% smaller** than under profiled virtual token counting, with **1.55% lower throughput**. On Qwen3.8-27B, the effect of dynamic placement on tenant fairness varied with the prefix assignment. [Qwen3-4B fairness report](/projects/cache-aware-llm-scheduling/report.pdf)
