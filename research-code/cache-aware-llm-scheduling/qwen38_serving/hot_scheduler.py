"""Admit a request with a materialized hybrid prefix into private native pages."""

from scheduler import HybridScheduler


class CheckpointScheduler(HybridScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        native_lookup = self.kv_cache_manager.get_computed_blocks

        def lookup(request):
            pages, native_tokens = native_lookup(request)
            extra = request.sampling_params.extra_args
            length = extra.get("checkpoint_tokens", 0)
            # A native hit can reference read-only pages shared by other requests.
            # A longer checkpoint receives an entirely new allocation.
            restore = bool(
                length > native_tokens and length < request.num_prompt_tokens
            )
            extra["restore_checkpoint"] = restore
            if restore:
                return self.kv_cache_manager.empty_kv_cache_blocks, length
            return pages, native_tokens

        self.kv_cache_manager.get_computed_blocks = lookup

    def schedule(self):
        output = super().schedule()
        resumed = {}
        for rid in output.scheduled_cached_reqs.resumed_req_ids:
            extra = self.requests[rid].sampling_params.extra_args
            if extra.get("restore_checkpoint"):
                resumed[rid] = (extra["checkpoint_key"], extra["checkpoint_tokens"])
        output.checkpoint_resumes = resumed
        return output

    def _mamba_block_aligned_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        start = request.num_computed_tokens + num_new_local_computed_tokens
        block = self.cache_config.block_size
        if (
            request.sampling_params.extra_args.get("restore_checkpoint")
            and start % block
        ):
            boundary = block - start % block
            if request.num_prompt_tokens >= start + boundary:
                return boundary if num_new_tokens >= boundary else 0
        return super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
