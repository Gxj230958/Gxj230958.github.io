---
layout: "study"
title: "Streaming Flash-KMeans: Exact Batched Lloyd Clustering on Ascend NPUs"
summary: "Streams distance assignment onto Cube units and updates centers with sorted FP32 reductions, preserving Lloyd iteration semantics. Runs 2.72–2.80× faster than tuned PyTorch at the video-example scale; real Wan2.1 features achieve 1.81× speedup with 75% lower peak memory."
weight: 1
tagline: "An Ascend 910B execution path for Flash-KMeans that runs complete Lloyd iterations 2.72–2.80× faster than tuned PyTorch at the video-example scale while using 56.8% less memory."
cover: "/covers/ascend-flash-kmeans.svg"
coverAlt: "Each Lloyd iteration streams distance tiles through the Cube units, sorts points by their nearest cluster ID and reduces them in FP32 to update the centers."
code: "https://github.com/Gxj230958/ascend-flash-kmeans"
report: "https://github.com/Gxj230958/ascend-flash-kmeans/blob/main/research/REPORT.md"
pr: "https://github.com/svg-project/flash-kmeans/pull/26"
---

The Ascend backend keeps only the best center seen so far for each point. It streams tiles through the NPU’s Cube units and sorts points by cluster ID before updating centers. On one Ascend 910B2C, five full Lloyd iterations ran **2.72–2.80× faster** than tuned PyTorch FP16 at the video-example scale.

## One Lloyd iteration on Ascend

{{< study-figure "kmeans-iteration" "Tiled distances update the running minimum for each point. Sorting IDs groups points for fixed-size FP32 reductions and normalization." >}}**The full distance matrix never needs to reside in memory.** The first four IDs in the lower example come from the four rows above. Each cluster accumulates point sums and counts before normalization.{{< /study-figure >}}

**Assignment.** The backend transposes and pads centers once per assignment, then streams token tiles through a bounded grid. Each tile compares ‖c‖² − 2x·c across centers. The omitted ‖x‖² term is constant for each point. Ties select the first center.

**Update.** Sorting IDs lets multiple programs reduce fixed-size chunks of a large cluster. The backend accumulates in FP32 and keeps the previous center for any empty cluster. This preserves the upstream stopping rule and estimator interface.

## Sensitivity to cluster imbalance

The synthetic workloads use 32 batches of 75,600 points with 128 features and 1,000 centers. Each implementation starts from the same points and centers. Timings include center packing, assignment, update and convergence checks.

{{< study-figure "kmeans-skew" "As dominant-source probability rises from zero to 90%, streaming takes 274.26 to 274.67 ms. Tuned PyTorch takes 747.11 to 768.59 ms." >}}**Skew affects the smaller-block baseline most.** Points show three-run means on Gaussian mixtures. Both PyTorch baselines use FP16 matrix products. The faster baseline was tuned on a separate input.{{< /study-figure >}}

Streaming used **706.35 MiB** of peak allocated memory, compared with 1,635.29 MiB for the speed-tuned baseline and 890.37 MiB for smaller blocks. Across these workloads, the largest relative objective difference was 1.31 × 10⁻⁸.

## Real attention features from Wan2.1

Query features from three prompts, three layers and three sampling steps yielded 27 tensors. Each tensor was clustered into 1,000 centers for ten iterations with each of three initialization seeds.

{{< study-figure "kmeans-wan" "One-stripe streaming took 36.08 ms and 40.95 MiB, compared with 65.33 ms and 164.11 MiB for tuned PyTorch FP16." >}}**The default uses one reduction stripe.** Markers show mean time and whiskers span the 81 timings for each method. Eight stripes required more memory with little change in mean time. Both streaming variants use FP32 reductions.{{< /study-figure >}}

Across the 81 paired comparisons with tuned PyTorch FP16, the geometric-mean speedup was **1.81×** (range 1.72–1.88×) and peak allocation fell **75%**. The largest relative objective difference against PyTorch FP32 was 5.02 × 10⁻⁵. The timing covers only clustering on extracted features.

[Benchmark protocol and reproduction commands](https://github.com/Gxj230958/ascend-flash-kmeans/blob/main/research/REPORT.md) · [Wan measurements](https://github.com/Gxj230958/ascend-flash-kmeans/tree/main/results/wan_summary)
