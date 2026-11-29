# Rank-Local Online Weight Updates on Ascend

Qwen3.8-27B online BF16 policy publication on Ascend 910B2C. Bounded in-place HCCL broadcast is the main transport baseline. With four inference ranks, sending the disjoint checkpoint intervals that each rank owns reduces per-receiver logical payload from 50.96 to 12.83 GiB. The median paired pause reduction is 34.7%. [Project page](https://gxj230958.github.io/research/online-weight-updates/) · [English report](https://gxj230958.github.io/projects/online-weight-updates/report.pdf) · [Qwen2.5-7B supplement](https://gxj230958.github.io/projects/online-weight-updates/qwen25-7b-report.pdf)

## Qwen3.8-27B evidence and figures

`qwen38-27b/runs/` contains the per-session JSON observations, paired timings, logical HCCL routes, cache successes and OOMs, and compact cold-reference outputs. Device IDs are physical. `qwen38-27b/capacity-sentinels.json` records the repeat-endpoint comparisons. Rebuild the summary, figures and English report from this directory with Python 3.11+, Matplotlib and the Typst CLI (or its Python binding).

```bash
python qwen38-27b/summary.py
python qwen38-27b/plot_publication.py --output qwen38-27b/figures
typst compile qwen38-27b/report_en.typ
```

## Repeating an update on a device host

Use the vLLM and Ascend revisions, build instructions and three Ascend patches below. Configure the two source trees and this study directory on `PYTHONPATH`. Use an idle set of 910B2C devices. Set `BASE` to the local Qwen3.8-27B checkpoint, `VARIANT` to a writable checkpoint directory and `ORACLE` to storage for independent per-rank cold loads. Leave sufficient device memory for resident weights and KV cache. The final visible device of a timing run is the sender. `benchmark.py` includes the visual weights while speculative MTP stays disabled. The generated alternate checkpoint changes only the vocabulary rows of the output head.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
python qwen38-27b/prepare_variant.py "$BASE" "$VARIANT"
common=(--base "$BASE" --instruct "$VARIANT" --tp 2 --context 2048 --kv-mib 4096 --reload direct --oracle "$ORACLE")
for version in base instruct; do
  ASCEND_RT_VISIBLE_DEVICES=0,1 python qwen38-27b/benchmark.py "${common[@]}" \
    --reference "$version" --output "./cold-$version.json"
done
ASCEND_RT_VISIBLE_DEVICES=0,1,2 python qwen38-27b/benchmark.py "${common[@]}" \
  --mode rank-segments --direct-min-mib 4 --verify --samples 2 --warmups 0 --output ./verify.json
for method in stream-all rank-segments; do
  ASCEND_RT_VISIBLE_DEVICES=0,1,2 python qwen38-27b/benchmark.py "${common[@]}" \
    --mode "$method" --direct-min-mib 4 --attribute --warmups 2 --samples 6 \
    --rollout-cycles 4 --rollout-cadences 1 --extra-rollout-output-tokens 32 --output "./$method.json"
done
```

TP4 uses four inference devices plus the sender. Set `HCCL_DETERMINISTIC=strict` and supply `--serial-sentinels --tp 4` for both cold references and measurements. For matched graph runs, enable `--graph --graph-capture-sizes 1 2 4 8 16` on both cold references and timing processes. Match the settings in each session when reproducing capacity endpoints or changing batch length. Each raw timing record gives the measured rounds and actual batch wall times. The isolated TP4 pair uses eight rollout cycles per output length.

## Implementation

- `streaming.py` obtains contiguous byte ranges from the live vLLM load plan. `streaming.patch` integrates direct destinations into the bounded HCCL receive loop and adds its CPU regression cases.
- `selector.py` enumerates transport choices for a post-KV memory budget. `inventory.py` reads BF16 checkpoint headers.
- `experiment.py` runs cold references, live updates, deterministic generation and allocator measurements. `probes.py` provides the optional layer and device tracing hooks.

## Qwen2.5-7B receiver run

Use vLLM at `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` and vLLM-Ascend at `dcc78d0773a0ebd45275148c18d02a3145356aa7`. The latter contains the underlying bounded transport. [Upstream HCCL implementation](https://github.com/vllm-project/vllm-ascend/pull/21288/files)

Apply the following patches to the Ascend checkout in order. Build the pinned platform plugin and native operators for the environment in section 4 of the report, activate CANN/NNAL, and make both source trees and this directory importable.

```bash
study_dir="$PWD"
git -C "$STUDY_ASCEND_SRC" apply "$study_dir/patches/lifecycle-baseline.patch"
git -C "$STUDY_ASCEND_SRC" apply "$study_dir/patches/baseline-stream-cache-control.patch"
git -C "$STUDY_ASCEND_SRC" apply "$study_dir/streaming.patch"
export PYTHONPATH="$STUDY_VLLM_SRC:$STUDY_ASCEND_SRC:$study_dir${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

Set `BASE` and `INSTRUCT` to the two local BF16 Qwen2.5-7B checkpoint directories. The following TP1 example assumes two idle, healthy 910B2C devices with physical IDs 0 and 1. The receiver occupies the first device and the trainer the second. Use the IDs available on your host.

```bash
for version in base instruct; do
  ASCEND_RT_VISIBLE_DEVICES=0 python experiment.py \
    --base "$BASE" --instruct "$INSTRUCT" --reference "$version" \
    --oracle ./oracle --output "./results/reference-$version.json"
done
ASCEND_RT_VISIBLE_DEVICES=0,1 python experiment.py \
  --base "$BASE" --instruct "$INSTRUCT" --oracle ./oracle \
  --mode stream --reload direct --slots 1 --kv-blocks 6550 \
  --warmups 0 --samples 2 --verify --attribute --output ./results/update.json
```

## Reading the result tables

- `results/capacity.csv` gives observed successes and failures for four 7B TP1 policies. One block holds 128 tokens. The bounded two-slot row gives a bracket; the other three rows have adjacent observed endpoints on their original device pairs.
- `results/holdouts.csv` compares predicted and observed peaks and block counts for two unseen layouts. The TP2 maximum pass exceeds the minimum OOM because outcomes overlapped across sessions.
- `results/fixed-capacity.csv` gives the median of three independent session statistics for each strategy at 786,432 KV tokens. Each session contains 50 measured updates after warm-up. Replay throughput includes updates and generation.

## Qwen2.5-7B supplementary figures

From this directory, run `python plot_project.py --output figures` with Matplotlib installed. Each figure is exported as SVG and PDF. The receiver illustration traces one hatched fragment from the trainer into live model storage, with a separate temporary matrix on the reassembly path.

`results/receiver-layout.csv` gives the two streamed tensor sizes and the largest remaining input from the 7B BF16 checkpoint inventory. `results/matched-peaks.csv` gives the largest whole-cycle receiver allocation increment across 50 measured cycles in each session, measured from the pre-update baseline. Both two-slot policies used the same physical NPU pair, direct reload, 128 MiB slots and 6,144 KV blocks. The figure reports the median of three independent session maxima per policy. Capacity endpoints in the adjacent panel come from the separate observations in `results/capacity.csv`.

## Concurrent rollout performance

The trainer holds both BF16 checkpoints in device memory. Use one visible rollout NPU for TP1, or two for TP2, followed by one trainer NPU. Create cold references for both versions with the corresponding `--tp` setting before running the version sentinels. At TP2 the all-eligible broadcast baseline is `--mode stream-all`. The row-shard transport is `--mode rank-lanes`. The row-and-column transport is `--mode rank-columns --direct-min-mib 16`. The peers receive into live weights; shared inputs stay on the common broadcast communicator.

```bash
for version in base instruct; do
  ASCEND_RT_VISIBLE_DEVICES=0,1 python experiment.py --tp 2 --base "$BASE" --instruct "$INSTRUCT" \
    --reference "$version" --oracle ./oracle --output "./reference-tp2-$version.json"
done
ASCEND_RT_VISIBLE_DEVICES=0,1,2 python experiment.py --tp 2 --base "$BASE" --instruct "$INSTRUCT" \
  --oracle ./oracle --reload direct --mode rank-columns --direct-min-mib 16 --kv-mib 50200 \
  --warmups 3 --samples 12 --rollout-cycles 2 --output ./tp2-session.json
python analyze_acceleration.py --from-tables results --output figures
```

Experiment manifests under `configs/` give the device group, output stem and command-line flags for each session. Map the devices to the equivalent local topology and supply local checkpoint and oracle paths. Five independent sessions per configuration measure alternating Base and Instruct with a complete update every batch or every four batches. Each batch has sixteen 512-token prompts and 128 generated tokens per request. The fixed-policy control runs two batches without an update. `results/acceleration-sessions.csv` records pause, replay rate and peak allocation. `results/rollout-sessions.csv` gives output rate, first-token latency and same-version sequence variation. The separate device intervals and prepacked broadcast references characterize communication and copying.

## Qwen2.5-7B profiling figures

```bash
python plot_project.py --output figures
python plot_handoff.py --output figures
```

`receiver.svg` and `parallel-handoff.svg` also have PDF versions. The upper panel of `parallel-handoff` plots the session medians in `results/acceleration-sessions.csv`. The lower panel uses `results/sender-hccl-relative.csv`, which records the start and duration of each HCCL operation relative to the first operation in its profiling round. `trace_acceleration.py` exports these intervals alongside the profile summary. `rollout-table.md` is generated from `results/rollout-sessions.csv` using matching session IDs for each pair.
