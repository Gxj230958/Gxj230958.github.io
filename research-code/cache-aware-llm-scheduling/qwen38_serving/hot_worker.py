"""One immutable, rank-local hybrid checkpoint per TP worker."""

from dataclasses import replace
from pathlib import Path
import time

import torch
from vllm.v1.kv_cache_interface import MambaSpec
from vllm_ascend.worker.worker import NPUWorker


class TextWorker(NPUWorker):
    def init_device(self):
        super().init_device()
        # The Ascend warm-up chooses embeddings for multimodal architectures.
        # Text-only execution supplies token IDs; graph capture needs that input.
        self.model_runner.is_multimodal_model = self.model_runner.supports_mm_inputs


class CheckpointWorker(TextWorker):
    capacity = 320 << 20

    def determine_available_memory(self):
        return super().determine_available_memory() - self.capacity

    def _storage(self):
        if not hasattr(self, "checkpoint_buffer"):
            self.checkpoint_buffer = torch.empty(
                self.capacity, dtype=torch.uint8, device=self.device
            )
            self.checkpoint_key = None
            self.copy_stats = []
        return self.checkpoint_buffer

    def _parts(self, blocks, length, recurrent_index):
        runner = self.model_runner
        context = runner.compilation_config.static_forward_context
        for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            page = group.kv_cache_spec.block_size
            for name in group.layer_names:
                for tensor in context[name].kv_cache[0]:
                    if isinstance(group.kv_cache_spec, MambaSpec):
                        yield tensor[blocks[group_id][recurrent_index]]
                    else:
                        kernel = tensor.shape[1]
                        for pos in range(0, length, page):
                            logical = blocks[group_id][pos // page]
                            count = min(page, length - pos)
                            assert page % kernel == 0 and count % kernel == 0
                            base = logical * (page // kernel)
                            yield tensor.narrow(0, base, count // kernel)

    def _copy(self, blocks, length, state_index, store):
        buf = self._storage()
        used = 0
        for part in self._parts(blocks, length, state_index):
            assert part.is_contiguous()
            raw = part.view(torch.uint8).view(-1)
            slot = buf.narrow(0, used, raw.numel())
            if store:
                slot.copy_(raw)
            else:
                raw.copy_(slot)
            used += raw.numel()
        return used

    @torch.inference_mode()
    def execute_model(self, scheduler_output):
        runner = self.model_runner
        restores = []
        for req in scheduler_output.scheduled_new_reqs:
            extra = req.sampling_params.extra_args
            if extra.get("restore_checkpoint"):
                restores.append(
                    (
                        req.req_id,
                        extra["checkpoint_key"],
                        req.num_computed_tokens,
                        req.block_ids,
                    )
                )
        resumed = getattr(scheduler_output, "checkpoint_resumes", {})
        if resumed:
            cached = scheduler_output.scheduled_cached_reqs
            for i, rid in enumerate(cached.req_ids):
                if rid in resumed:
                    key, length = resumed[rid]
                    restores.append((rid, key, length, cached.new_block_ids[i]))
        for rid, key, length, blocks in restores:
            if (key, length) != self.checkpoint_key:
                raise RuntimeError("requested checkpoint is not resident")
            end = length + scheduler_output.num_scheduled_tokens[rid]
            index = (end - 1) // runner.cache_config.block_size
            runner.mamba_state_idx[rid] = index
            start = torch.npu.Event(enable_timing=True)
            end_copy = torch.npu.Event(enable_timing=True)
            start.record()
            self._copy(blocks, length, index, False)
            end_copy.record()
            self.copy_stats.append((length, start, end_copy))
        if resumed:
            # Resumes already have valid recurrent state in their new private
            # block. Native preprocessing would otherwise discard its index.
            from vllm.v1.worker import mamba_utils

            native = mamba_utils.preprocess_mamba

            def preprocess(output, *args, **kwargs):
                cached = replace(
                    output.scheduled_cached_reqs,
                    resumed_req_ids=output.scheduled_cached_reqs.resumed_req_ids
                    - resumed.keys(),
                )
                cleaned = replace(
                    output,
                    scheduled_cached_reqs=cached,
                    preempted_req_ids=(output.preempted_req_ids or set())
                    - resumed.keys(),
                )
                return native(cleaned, *args, **kwargs)

            mamba_utils.preprocess_mamba = preprocess
            try:
                result = super().execute_model(scheduler_output)
            finally:
                mamba_utils.preprocess_mamba = native
        else:
            result = super().execute_model(scheduler_output)
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            req = runner.requests[rid]
            extra = req.sampling_params.extra_args
            if (
                self.rank == 0
                and extra.get("logit_path")
                and req.num_computed_tokens + count == len(req.prompt_token_ids)
            ):
                index = runner.input_batch.req_id_to_index[rid]
                logits = runner.execute_model_state.logits[index].detach().cpu().float()
                torch.save(
                    logits,
                    extra["logit_path"] + "-" + extra["logical_request_id"] + ".pt",
                )
            key = extra.get("capture_checkpoint")
            if key is not None and req.num_computed_tokens + count == len(
                req.prompt_token_ids
            ):
                length = len(req.prompt_token_ids)
                index = (length - 1) // runner.cache_config.block_size
                self.checkpoint_size = self._copy(req.block_ids, length, index, True)
                self.checkpoint_key = (key, length)
        return result

    @torch.inference_mode()
    def checkpoint_io(self, op, directory="", key=None, length=0, sizes=None):
        buf = self._storage()
        if op == "clear":
            self.checkpoint_key = None
            self.copy_stats.clear()
        elif op == "timings":
            torch.npu.synchronize()
            samples = [(n, a.elapsed_time(b)) for n, a, b in self.copy_stats]
            self.copy_stats.clear()
            return dict(rank=self.rank, restore_ms=samples)
        elif op == "export" or op == "import":
            rank = self.rank
            path = Path(directory) / f"rank-{rank}.bin"
            begin = time.perf_counter()
            if op == "export":
                assert self.checkpoint_key == (key, length)
                size = self.checkpoint_size
                with path.open("wb") as out:
                    out.truncate(size)
            else:
                size = sizes[rank]
                assert path.stat().st_size == size and size <= self.capacity
            host = torch.from_file(str(path), shared=True, size=size, dtype=torch.uint8)
            if op == "export":
                host.copy_(buf[:size])
            else:
                buf[:size].copy_(host)
                self.checkpoint_key = (key, length)
                self.checkpoint_size = size
            torch.npu.synchronize()
            return dict(rank=rank, bytes=size, seconds=time.perf_counter() - begin)
        return dict(
            rank=self.rank,
            key=self.checkpoint_key,
            bytes=getattr(self, "checkpoint_size", 0) if self.checkpoint_key else 0,
        )
