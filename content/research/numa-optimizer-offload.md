---
layout: "study"
title: "Concurrent CPU Adam Updates for DeepSpeed Offload"
summary: "DeepSpeed’s native CPU Adam update held Python’s interpreter lock, stalling other workers. Releasing the lock after copying each call’s optimizer state sped up complete Qwen3-0.6B training steps by 1.151× in a four-worker offload pipeline on one Ascend 910B. Merged in DeepSpeed #9035."
weight: -1
cover: "/covers/deepspeed-cpu-adam.svg"
coverAlt: "Holding the GIL serializes CPU Adam updates. After a short locked snapshot, workers can update independent buckets concurrently. Median training step speedup was 1.151× on Qwen3-0.6B."
code: "https://github.com/deepspeedai/DeepSpeed/blob/71ee91cf28a58432322eacaadf9c46613237baf8/csrc/adam/cpu_adam_impl.cpp"
report: "/reports/deepspeed-cpu-adam.pdf"
pr: "https://github.com/deepspeedai/DeepSpeed/pull/9035"
---

DeepSpeed held the Python interpreter lock (GIL) throughout each native CPU Adam update. **Releasing it after a short state snapshot** let other workers update independent buckets. With four workers on Qwen3-0.6B, the median training step speedup was **1.151×**. The change merged in [DeepSpeed #9035](https://github.com/deepspeedai/DeepSpeed/pull/9035).

## What stays under the lock {#what-changes-during-an-update}

{{< study-figure "adam-snapshot" "Two calls share a step counter. A private gradient scale and optional BF16 destination let their CPU updates overlap after releasing the lock." >}}**Calls share an optimizer ID, but keep their own arguments.** Worker A uses scale 1. Worker B keeps its own scale and BF16 copy destination. The timeline illustrates two of the workers. [Original PDF](/projects/deepspeed-cpu-adam/figures/per-call-state.pdf){{< /study-figure >}}

A training thread can now schedule gradient transfers and weight returns while CPU workers update independent parameter buckets. DeepSpeed keeps the GIL while updating the shared step state. Each native call takes a snapshot with its own gradient scale and optional BF16 copy destination, then releases the GIL for the update.

## End-to-end training results

{{< study-figure "adam-pairs" "The step speedups for seeds 700, 701 and 702 were 1.145×, 1.151× and 1.156×. The optimizer saved 90.6 to 99.1 ms." >}}**The optimizer accounts for most of the savings.** Squares show optimizer time and circles show complete step time. Each value is a median of six timed steps after two warmups. Phase medians are independent. [Individual steps and phase breakdown](/projects/deepspeed-cpu-adam/figures/paired-training.pdf) · [Raw runs](https://github.com/Gxj230958/numa-optimizer-offload/tree/main/results/cpu_adam_comparison){{< /study-figure >}}

Both builds used one Ascend 910B, the same four-worker pipeline, compiler flags and inputs. Across all six runs, **peak NPU allocation stayed at 3.764 GiB**. Gradient norms matched for every paired step and the largest absolute loss difference was 4.77 × 10⁻⁷. [Paired measurements](https://github.com/Gxj230958/numa-optimizer-offload/blob/main/results/cpu_adam_comparison/summary.json)

## NUMA-aware offload study

The wider study measured the effect of overlapping gradient staging, CPU AdamW and weight returns. Against independently tuned synchronous offload, the pipeline sped up complete training steps by 1.43×, 1.52× and 1.59× on Qwen3-0.6B, 1.7B and 4B, respectively. Against DeepSpeed ZeRO-Offload, the pipeline was faster on 0.6B, had overlapping timings on 1.7B and took 8.52% longer per step on 4B. [Experiment code](https://github.com/Gxj230958/numa-optimizer-offload) · [Full offload study](https://github.com/Gxj230958/numa-optimizer-offload/blob/main/reports/technical_report.md)
