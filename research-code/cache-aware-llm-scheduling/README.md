# Hybrid prefix checkpoints for Qwen3.8-27B serving

The vLLM Ascend worker stores attention KV together with terminal convolution and Gated DeltaNet state. Dynamic routing reduced P95 time to first token by 27.5% on a Mooncake Conversation window and 7.8% on a Tool & Agent window on eight TP2 replicas. Including setup, generated tokens per second fell by 3.7% on both windows. [Project page](https://gxj230958.github.io/internship/cache-aware-llm-scheduling/) · [English report](https://gxj230958.github.io/projects/cache-aware-llm-scheduling/hybrid-checkpoints.pdf)

## Implementation

- [Checkpoint worker](qwen38_serving/hot_worker.py) and [local scheduler](qwen38_serving/hot_scheduler.py) for rank-matched capture and restore.
- [Placement policy](qwen38_serving/placement.py) and [streaming server](qwen38_serving/server.py) for resident reuse, import and recomputation.
- [Trial driver](qwen38_serving/checkpoint_trial.py), [stream replay](qwen38_serving/replay.py) and [correctness probes](qwen38_serving/hot_check.py).
- [Transfer medians](measurements/checkpoint-transfer.csv), [per-window measurements](measurements/checkpoint-serving.csv), [SWE-smith measurements](measurements/swe-smith.csv) and [tenant gaps](measurements/fairness.json). The four-device transfer measurements use eager execution. The sixteen-device serving results use full decode graphs.
- [Original Qwen3-4B code, upstream patches and paired tenant workloads](https://github.com/Gxj230958/cache-aware-llm-scheduling).

## Reproduce

Copy the included `qwen38_serving/` directory into the root of the original Qwen3-4B research repository linked above. Its [environment instructions](https://github.com/Gxj230958/cache-aware-llm-scheduling/blob/main/README.md) cover the Ascend source tree, compiled operators and Python environment expected by the launcher. Use vLLM 0.18, the matching Ascend runtime, Qwen3.8-27B BF16 weights and the [Mooncake FAST’25 trace release](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release). Set `QWEN_MODEL_DIR` to the local weights and `MOONCAKE_TRACE_DIR` to the release’s traces directory. The launcher checks each selected 910B2C pair before starting a replica.

```bash
bash qwen38_serving/run.sh checkpoint-check 14,15 /tmp/q38-check
bash qwen38_serving/run.sh checkpoints --pairs 0,1 2,3 --output /tmp/q38-transfer
bash qwen38_serving/run.sh checkpoints --graph --screen --seqs 8 \
  --pairs 0,1 2,3 4,5 6,7 8,9 10,11 12,13 14,15 --output /tmp/q38-screen
```

For the tool-trajectory control, download the 12 public dataset rows in the [sample manifest](measurements/swe-smith.json). Run `python qwen38_serving/swe_trace.py rows.json "$QWEN_MODEL_DIR" swe.jsonl` and add `--prepared-trace swe.jsonl` to the screen command. Warm-up and evaluation tasks are disjoint. The screen measures two turns per evaluation task. To render the portfolio figures from the included data, run `python figures.py ./figures` with Matplotlib installed.
