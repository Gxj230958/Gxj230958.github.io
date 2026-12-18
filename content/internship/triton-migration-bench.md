---
title: "TritonMigrationBench"
weight: 1
layout: "study"
aliases: ["/internship/heterogeneous-triton-benchmark/"]
summary: "TritonMigrationBench evaluates how well language models and agents port production kernels across accelerators. Its 101 tasks pair GPU Triton kernels from vLLM and SGLang with numerical references and a device evaluation protocol for Ascend 910B."
contribution: "Xingjian Guo · Digital Infrastructure Group, Shanghai Innovation Institute. Led corpus design, evaluation integrity, numerical grading and the streaming evaluator."
cover: "/covers/triton-migration-bench.svg"
coverAlt: "An agent ports GPU Triton kernels to Ascend 910B. Output checks and timing completed on all shapes for 32 of 36 single-op, 24 of 35 fused and 17 of 30 multi-stage tasks."
code: "https://github.com/Gxj230958/TritonMigrationBench"
codeLabel: "GitHub"
---

Can a model port a production GPU kernel to a different accelerator while preserving its behavior? TritonMigrationBench pairs **101 GPU Triton kernels** with numerical references and held-out shapes. In the Ascend 910B campaign, the evaluated ports completed correctness checks and timing on every required shape for **73 tasks**.

{{< study-figure "migration-coverage" "Full validation covered 32 of 36 single-op, 24 of 35 fused and 17 of 30 multi-stage tasks. Numerical errors accounted for 15 of 28 incomplete tasks." >}}**Each tile is one task.** Colored tiles passed all required shapes, including recorded retries. Gray tiles are broken down below by cause. These results describe the candidates evaluated in this campaign.{{< /study-figure >}}

## What a port must preserve {#1-motivation-and-problem-formulation}

An agent receives a working production kernel and its contract, then submits a Triton implementation for the target device. A new tile size changes memory traffic. A different accumulation order can shift a result across a rounding boundary. Both decisions matter when serving the same model across [accelerator families](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues).

The Digital Infrastructure Group at Shanghai Innovation Institute studies whether training models to migrate working kernels yields better implementations than generating them from operator specifications alone. This benchmark supplies the migration side of that comparison. [Benchmark overview](https://github.com/Gxj230958/TritonMigrationBench)

### Building the corpus {#2-architecture-aware-benchmark-construction}

The corpus contains **61 kernels from vLLM and 40 from SGLang**. Selection follows the dependencies a port must preserve. The **36 single-operation tasks** include copying a request’s active KV-cache page indices in order. The **35 fused tasks** include producing both a quantized activation and its scale. The **30 multi-stage tasks** include recurrent updates whose output state becomes the next chunk’s input. Each task pairs a frozen upstream kernel with a reference computation and a set of public and held-out input shapes. [Task selection](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/kernel-select.md)

### FP8 storage and software conversion

The 910B can store FP8 values, while its Cube and Vector units lack native FP8 arithmetic. That distinction changes which tasks make a meaningful target. Matrix products that depend on native FP8 multiply–accumulate were excluded. A fused vLLM kernel from a mixture-of-experts layer was retained. It computes SiLU and multiplication in higher precision, derives one scale per 128 activation values, and converts the scaled output to E4M3 in software. The downstream consumer receives both the FP8 values and their FP32 scales. [FP8 reference](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/tasks/level2/L2_13_silu_mul_fp8_quant_deep_gemm/oracle_pytorch.py)

### INT8 matrix execution and memory layout

The 910B does support native INT8 matrix products on its Cube unit. In the W8A8 task, the port must use a tiled dot product. For each block along the reduction dimension, the kernel scales the integer partial product and accumulates it in FP32. The stored weight tensor has shape `[N, K]`, but the operation consumes its transpose. Advancing the weight pointer along the wrong stride changes which values enter the dot product, even when all output shapes look correct. The contract records the operand layout, scale indexing and final cast. [W8A8 task contract](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/tasks/level2/L2_17_w8a8_block_int8_matmul/contract.md)

{{< study-figure "migration-paths" "FP8 gated activations need E4M3 software conversion and an FP32 scale. W8A8 uses a native INT8 dot product with transposed weights and an FP32 sum." >}}**Storage and arithmetic impose different constraints.** On the Vector path, z is the gated activation. On the Cube path, each transposed weight tile uses the original storage strides.{{< /study-figure >}}

## Keeping evaluation independent {#3-evaluation-integrity}

### Three-process model

A fast timing record is meaningful only if the measured call performed the required work. The evaluator keeps the reference and verdict in a trusted parent process. Static checks screen submissions for disallowed fallback paths. A fresh child receives input tensors, executes the candidate and returns its output. The parent reconstructs oracle inputs from the seed or loads a reference captured for that shape, so an in-place write by the candidate cannot change the expected answer. [Process isolation](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/process_isolation.md)

The runner tears down the correctness process group and reclaims its scratch space. Each child has a separate compile cache and device context. The verified-runner design also specifies OS-level confinement.

A second child starts the timing pass with fresh process state. The parent selects **10 of 100 measured invocations** for output checks and compares the output of the timed call itself. Synchronized host timing is cross-checked with device events. Profiler evidence establishes that work actually ran on the accelerator. One profiled invocation is excluded, leaving **99 durations per shape**. An incomplete pass cannot contribute a valid latency. For tasks with a single offline reference, sampled calls reuse its input seed, which limits the diversity of that particular check. [Timing protocol](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/timing_arbitration.md) · [Streaming protocol](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/streaming_evaluation.md)

### Lifetime and backpressure

A sampled call can return both an output tensor and a raw device trace. The trusted profiler parser handles the trace separately from candidate code. The final release acknowledgement keeps the next trial from overlapping the current trial’s live payload. [Source sequence](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/streaming_evaluation.md#lifetime-and-backpressure)

{{< study-figure "migration-workers" "One parent retains reference outputs across two isolated workers. A trial ends when the parent confirms consumption and the worker confirms release." >}}**The parent controls both scoring and memory lifetime.** The lower sequence shows selected messages for a sampled trial. The parent waits for the final acknowledgement before building the next payload.{{< /study-figure >}}

## Numerical agreement and coverage {#4-numerical-equivalence-and-performance-evaluation}

### Two correctness checks {#two-correctness-layers}

The evaluator separates the fidelity of the extracted GPU kernel from the numerical accuracy of the submitted port.

- **S2 · Extraction fidelity.** During corpus construction, the standalone kernel must match the upstream GPU call bit for bit, including aliases and mutated inputs.
- **C2 · Oracle equivalence.** The grader compares each port with an independent PyTorch computation or captured outputs using the task’s assigned tolerance. The provider also runs this check on the source GPU. [Two correctness layers](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/correctness_model.md#1-two-correctness-layers-the-most-confused-point)

In the fused FP8 task, **1.000 and 1.125** are adjacent E4M3 values. Up to 1% of finite entries may differ by one representable step. A larger distance fails. An independent floating-point tolerance applies to the FP32 scales. This task completed both device passes on **44 of 44 shapes**.

The scoring specification fixes the eligible task set in advance. Missing or incorrect tasks stay in the denominator, and a fallback implementation earns no correctness credit. The proposed ranking requires at least 70% native correctness coverage. For each shape, the Roofline model estimates the minimum time for its arithmetic and for its data movement, then takes the larger bound. Dividing that bound by measured 910B latency gives an efficiency estimate that can be aggregated across shapes. The release reports correctness and raw device timings. End-to-end Roofline ranking remains a design target. [Scoring specification](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/scoring_spec.md) · [Release status](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/README.md#status)

### Where ports failed

The campaign covered **3,078 of 4,169 task–shape pairs**. Of the 28 incomplete tasks in Fig. 1, 15 had numerical failures, six had compilation failures and five hit artifact or contract blockers. One failed on device and one candidate violated its contract. [Per-task records](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/scripts/internal/evidence/streaming-evaluation-2026-10-10/task-results.md)

## Scaling the streaming evaluator {#5-streaming-evaluation-and-resource-scaling}

One batched matrix-multiply shape requires **6.98 GB** of input tensors for a single invocation. Preparing its 10 warmups and 100 measured calls in advance would require approximately **768 GB** of serialized inputs, before counting outputs, reference tensors or other shapes. This estimate from the shape specification explains how an evaluator can run out of host resources even when one kernel invocation fits on the device. [Workload and experiment](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/experiments/streaming-evaluation-2026-10-10.md)

The original evaluator materialized inputs up front and retained outputs for later checks. Lazily constructing tensors shortened their memory lifetime, but serialized trial files still accumulated. The streaming evaluator builds a single trial from its seed, passes the tensors using a sealed in-memory file descriptor, validates the result immediately, and releases the payload before constructing the next trial. Only timing and verdict records accumulate. Input construction, transfer and reference checks take place outside the measured kernel call. [Evaluator design](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/streaming_evaluation.md)

### Controlled resource measurements

Streaming brought the CPU evaluator’s peak temporary files from **419.49 MB to 24.20 KB**, a **17,337-fold reduction**. On the 910B task, peak host process-tree RSS fell **68.2%** relative to eager evaluation. Lazy evaluation reached the lowest RSS but retained the full temporary-file footprint in the CPU comparison.

{{< study-figure "migration-streaming" "Peak host RSS fell from 15.66 GB to 4.99 GB with streaming, but full runs took 7.3% longer on CPU and 2.9% longer on Ascend." >}}**Less live state, more synchronization.** The 40-shape 910B bias workload used one run per version. The four-shape CPU comparison held seeds and candidate code fixed.{{< /study-figure >}}

| Workload and metric | Eager | Lazy | Streaming |
|---|---:|---:|---:|
| CPU · peak temporary files | 419.49 MB | 419.49 MB | **24.20 KB** |
| CPU · first candidate call (s) | 1.654 | 1.097 | **1.070** |
| CPU · total elapsed (s) | 3.600 | 3.522 | 3.863 |
| 910B · peak host tree RSS (GB) | 15.66 | **2.89** | 4.99 |
| 910B · total elapsed (s) | 324.55 | 299.54 | 333.82 |

The CPU evaluator started the first call **35.3% sooner**. Per-trial synchronization and receiver workspace account for part of the extra elapsed time. Sizes use decimal units.

A separate CPU test held input size fixed and increased the workload from one to 16 shapes. At 20, 320 and 1,600 measured calls, peak process-tree RSS was **511.4, 527.2 and 528.2 MB**, respectively. Temporary files peaked at **24,196 bytes** in all three runs. [Controlled measurements and scaling experiments](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/experiments/streaming-evaluation-2026-10-10.md#controlled-cpu-comparison)
