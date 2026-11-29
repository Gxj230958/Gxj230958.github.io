---
title: "TritonMigrationBench"
weight: 1
layout: "migration-study"
aliases: ["/internship/heterogeneous-triton-benchmark/"]
summary: "TritonMigrationBench evaluates how well language models and agents port production kernels across accelerators. Its 101 tasks pair GPU Triton kernels from vLLM and SGLang with numerical references and a device evaluation protocol for Ascend 910B."
contribution: "Xingjian Guo · Digital Infrastructure Group, Shanghai Innovation Institute. Led corpus design, evaluation integrity, numerical grading and the streaming evaluator."
cover: "/projects/triton-migration-bench/cover.svg"
coverAlt: "An agent ports a production GPU Triton kernel to 910B. A trusted evaluator checks its output against a reference and measures device latency."
code: "https://github.com/Gxj230958/TritonMigrationBench"
codeLabel: "GitHub"
---

## 1. Motivation and Problem Formulation

Serving the same language model on several accelerator families creates a maintenance problem. Anthropic, for example, has described serving Claude on GPUs, TPUs and Trainium while holding the implementations to the same quality standard. At the kernel level, an engineer can reuse the idea behind a tiled matrix product or a fused reduction. Preserving its behavior on another device still takes manual work. A change in tile size alters memory traffic, and a change in accumulation order can shift a result across a rounding boundary. Each upstream change can reopen those decisions. [Deployment example](https://www.anthropic.com/research/a-postmortem-of-three-recent-issues)

The Digital Infrastructure Group at Shanghai Innovation Institute studies whether training models to migrate working production kernels yields better target implementations than generating kernels from an operator specification alone. Standard kernel-generation tasks often start from a high-level operation. **TritonMigrationBench supplies the working source kernel as part of the task.** A model or agent receives the production GPU Triton implementation and its contract, then submits a Triton port for Ascend 910B. Compilation, numerical agreement and measured execution on the target provide distinct evidence about the port. The benchmark supplies the migration side of the proposed comparison. [Benchmark overview](https://github.com/Gxj230958/TritonMigrationBench)

## 2. Architecture-Aware Benchmark Construction

The corpus contains **61 kernels from vLLM and 40 from SGLang**. Selection follows the dependencies a port must preserve. The **36 single-operation tasks** include copying a request’s active KV-cache page indices in order. The **35 fused tasks** include producing both a quantized activation and its scale. The **30 multi-stage tasks** include recurrent updates whose output state becomes the next chunk’s input. Each task pairs a frozen upstream kernel with a reference computation and a set of public and held-out input shapes. [Task selection](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/kernel-select.md)

### FP8 Storage and Software Conversion

The 910B can store FP8 values, while its Cube and Vector units lack native FP8 arithmetic. That distinction changes which tasks make a meaningful target. Matrix products that depend on native FP8 multiply–accumulate were excluded. A fused vLLM kernel from a mixture-of-experts layer was retained. It computes SiLU and multiplication in higher precision, derives one scale per 128 activation values, and converts the scaled output to E4M3 in software. The downstream consumer receives both the FP8 values and their FP32 scales. [FP8 reference](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/tasks/level2/L2_13_silu_mul_fp8_quant_deep_gemm/oracle_pytorch.py)

### INT8 Matrix Execution and Memory Layout

The 910B does support native INT8 matrix products on its Cube unit. In the W8A8 task, the port must use a tiled dot product. For each block along the reduction dimension, the kernel scales the integer partial product and accumulates it in FP32. The stored weight tensor has shape `[N, K]`, but the operation consumes its transpose. Advancing the weight pointer along the wrong stride changes which values enter the dot product, even when all output shapes look correct. The contract records the operand layout, scale indexing and final cast. [W8A8 task contract](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/tasks/level2/L2_17_w8a8_block_int8_matmul/contract.md)

{{< figure src="/projects/triton-migration-bench/hardware.svg" link="/projects/triton-migration-bench/hardware.svg" alt="Two 910B execution paths. A vector activation writes E4M3 codes and an FP32 scale. An INT8 Cube dot product consumes tiled weights in transposed order and accumulates scaled partials in FP32." caption="Figure 1. Two quantized GPU kernels impose different requirements on the target. In the MoE activation, FP8 is an output format. In W8A8 GEMM, INT8 is the arithmetic input to the matrix unit." >}}

## 3. Evaluation Integrity

A fast timing record is meaningful only if the measured call performed the required work. The evaluator keeps the reference and verdict in a trusted parent process. Static checks screen submissions for disallowed fallback paths. A fresh child receives input tensors, executes the candidate and returns its output. The parent reconstructs oracle inputs from the seed or loads a reference captured for that shape, so an in-place write by the candidate cannot change the expected answer. [Process isolation](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/process_isolation.md)

A second child starts the timing pass with fresh process state. The parent selects **10 of 100 measured invocations** for output checks and compares the output of the timed call itself. Synchronized host timing is cross-checked with device events. Profiler evidence establishes that work actually ran on the accelerator. One profiled invocation is excluded, leaving **99 durations per shape**. An incomplete pass cannot contribute a valid latency. For tasks with a single offline reference, sampled calls reuse its input seed, which limits the diversity of that particular check. [Timing protocol](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/timing_arbitration.md) · [Streaming protocol](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/streaming_evaluation.md)

{{< figure src="/projects/triton-migration-bench/protocol.svg" link="/projects/triton-migration-bench/protocol.svg" alt="Sequence diagram showing the trusted evaluator sending inputs to separate correctness and timing workers. Outputs return to the parent for reference comparison; timed samples come from the measured call." caption="Figure 2. The parent owns input selection and both verdicts. Process separation resets candidate state between passes. Sampled outputs tie numerical evidence to the same invocations used for timing." >}}

## 4. Numerical Equivalence and Performance Evaluation

Validation begins when a task enters the corpus. The extracted GPU kernel is checked against the upstream call for bitwise agreement, including mutations and aliasing. Candidate ports are compared shape by shape against an independent PyTorch computation or captured reference outputs. The comparison follows the output type. In the fused FP8 task, **1.000 and 1.125** are adjacent E4M3 values. Up to 1% of finite entries may differ by one representable step. A larger distance fails. An independent floating-point tolerance applies to the FP32 scales. This task completed both device passes on **44 of 44 shapes**. [Correctness model](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/correctness_model.md)

The scoring specification fixes the eligible task set in advance. Missing or incorrect tasks stay in the denominator, and a fallback implementation earns no correctness credit. The proposed ranking requires at least 70% native correctness coverage. For each shape, the Roofline model estimates the minimum time for its arithmetic and for its data movement, then takes the larger bound. Dividing that bound by measured 910B latency gives an efficiency estimate that can be aggregated across shapes. The release reports correctness and raw device timings. End-to-end Roofline ranking remains a design target. [Scoring specification](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/scoring_spec.md) · [Release status](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/README.md#status)

{{< figure src="/projects/triton-migration-bench/device-results.svg" link="/projects/triton-migration-bench/device-results.svg" alt="Full device validation covered 32 of 36 single-operation tasks, 24 of 35 fused tasks and 17 of 30 multi-stage tasks." caption="Figure 3. Complete coverage requires correctness and timing on every required shape of a task. Bars show the fraction of all tasks in each tier completed by the evaluated candidates, including recorded retries." >}}

Across the device campaign, **73 of 101 tasks** completed validation and timing on every required shape, covering **3,078 of 4,169 task–shape pairs**. Of the 28 incomplete tasks, 15 had numerical failures, six had compilation failures, five encountered artifact or contract blockers, one failed during device execution and one candidate violated its contract. These counts describe the candidates evaluated in this campaign. [Per-task records](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/scripts/internal/evidence/streaming-evaluation-2026-10-10/task-results.md)

## 5. Streaming Evaluation and Resource Scaling

One batched matrix-multiply shape requires **6.98 GB** of input tensors for a single invocation. Preparing its 10 warmups and 100 measured calls in advance would require approximately **768 GB** of serialized inputs, before counting outputs, reference tensors or other shapes. This estimate from the shape specification explains how an evaluator can run out of host resources even when one kernel invocation fits on the device. [Workload and experiment](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/experiments/streaming-evaluation-2026-10-10.md)

The original evaluator materialized inputs up front and retained outputs for later checks. Lazily constructing tensors shortened their memory lifetime, but serialized trial files still accumulated. The streaming evaluator builds a single trial from its seed, passes the tensors using a sealed in-memory file descriptor, validates the result immediately, and releases the payload before constructing the next trial. Only timing and verdict records accumulate. Input construction, transfer and reference checks take place outside the measured kernel call. [Evaluator design](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/reference/streaming_evaluation.md)

{{< figure src="/projects/triton-migration-bench/lifetime.svg" link="/projects/triton-migration-bench/lifetime.svg" alt="Three illustrative trials share one time axis. Eager evaluation retains all trial payloads before and during execution. Streaming constructs and releases each trial in sequence." caption="Figure 4. Each strip follows the lifetime of one trial’s payload. Streaming bounds the live trial data by the largest active trial. Bar lengths illustrate ownership and release order." >}}

### Controlled Resource Measurements

| Workload and metric | Eager | Lazy | Streaming |
|---|---:|---:|---:|
| CPU · peak temporary files | 419.49 MB | 419.49 MB | **24.20 KB** |
| CPU · first candidate call (s) | 1.654 | 1.097 | **1.070** |
| CPU · total elapsed (s) | 3.600 | 3.522 | 3.863 |
| 910B · peak host tree RSS (GB) | 15.66 | **2.89** | 4.99 |
| 910B · total elapsed (s) | 324.55 | 299.54 | 333.82 |

The CPU comparison used four shapes with identical seeds and candidate code. Streaming removed the accumulation of trial files and started the first call sooner. Per-trial synchronization increased total elapsed time. On a separate 40-shape 910B bias task, the intermediate lazy version achieved the lowest peak host RSS. Streaming also needed space for the receiver and parser. The device comparison used one run per version. Sizes use decimal units. [Controlled CPU and device measurements](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/experiments/streaming-evaluation-2026-10-10.md)
