import json
from pathlib import Path

BLOCK = 1536


def control(directory, mode, log, mixed_blocks, **limits):
    path = directory / "control.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(mode=mode, log=log, mixed_blocks=mixed_blocks, **limits))
    )
    temp.replace(path)


def engine_args(model, directory, costs, seqs=8, budget=12288):
    return dict(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=32768,
        max_num_seqs=seqs,
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=BLOCK,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        enable_chunked_prefill=True,
        enforce_eager=True,
        async_scheduling=False,
        language_model_only=True,
        skip_tokenizer_init=True,
        disable_log_stats=True,
        gpu_memory_utilization=0.78,
        prefix_caching_hash_algo="sha256",
        scheduler_cls="scheduler.HybridScheduler",
        additional_config={
            "study_dir": str(directory.resolve()),
            "compute_service": dict(
                accounting="fcfs",
                coefficients=costs["coefficients"],
                profiled_coefficients=costs["profiled_coefficients"],
            ),
        },
    )


def seed_costs():
    return json.loads(Path(__file__).with_name("pilot-costs.json").read_text())
