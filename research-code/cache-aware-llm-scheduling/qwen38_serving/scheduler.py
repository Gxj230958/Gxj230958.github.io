"""Instrumented FCFS, published virtual-service policy and hybrid-state scheduling."""

import json
import time
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id
from vllm_ascend.core.compute_service import CostModel, ServiceLedger
from vllm_ascend.core.compute_service_scheduler import ComputeServiceScheduler


class HybridScheduler(ComputeServiceScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.directory = Path(self.vllm_config.additional_config["study_dir"])
        self.managers = self.kv_cache_manager.coordinator.single_type_managers
        self.mamba_groups = [
            i for i, m in enumerate(self.managers) if isinstance(m, MambaManager)
        ]
        assert self.mamba_groups and len(self.mamba_groups) < len(self.managers)
        self.engine_slots = self.max_num_running_reqs
        self.engine_budget = self.max_num_scheduled_tokens
        self.control = {}
        self.read_control()
        self.step_number = 0

    def read_control(self):
        path = self.directory / "control.json"
        if getattr(self, "control_time", None) == path.stat().st_mtime_ns:
            return
        self.control = json.loads(path.read_text())
        self.control_time = path.stat().st_mtime_ns
        self.max_num_running_reqs = min(
            self.engine_slots, self.control.get("slots", self.engine_slots)
        )
        self.max_num_scheduled_tokens = min(
            self.engine_budget, self.control.get("budget", self.engine_budget)
        )
        self.ledger = ServiceLedger()
        self.token_progress = {}
        self.pending_work = []
        self.accounting = self.control["mode"]
        if self.control.get("accounting"):
            calibration = self.control["accounting"]
            self.cost_model = CostModel(**calibration["coefficients"])
            self.profiled_coefficients = calibration["profiled_coefficients"]
        self.step_number = 0
        self.replay_index = 0

    def add_request(self, request):
        self.read_control()
        if self.accounting in ("weighted_system", "profiled"):
            return super().add_request(request)
        return Scheduler.add_request(self, request)

    def _select_waiting_queue_for_scheduling(self):
        queue = super()._select_waiting_queue_for_scheduling()
        while queue and any(
            self.managers[i].cached_blocks_this_step for i in self.mamba_groups
        ):
            head = queue.peek_request()
            if head.num_computed_tokens or head.skip_reading_prefix_cache:
                break
            groups, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
                head.block_hashes, head.num_tokens - 1
            )
            if not any(
                groups[i]
                and groups[i][-1].block_hash in self.managers[i].cached_blocks_this_step
                for i in self.mamba_groups
            ):
                break
            self.conflicts += 1
            if (
                self.accounting != "hybrid"
                or len(self.waiting) + len(self.skipped_waiting) <= 1
            ):
                break
            self.deferred.append(queue.pop_request())
            queue = super()._select_waiting_queue_for_scheduling()
        return queue

    def schedule(self):
        self.read_control()
        self.deferred = []
        self.conflicts = 0
        old = {
            r.request_id: (
                r.sampling_params.extra_args["logical_request_id"],
                r.num_computed_tokens,
            )
            for r in self.running
        }
        forced = None
        if self.accounting == "reference" and self.running:
            r = self.running[0]
            cuts = self.control["cuts"]
            if (
                self.replay_index < len(cuts)
                and r.num_computed_tokens == cuts[self.replay_index]
            ):
                self.running.remove(r)
                self._preempt_request(r, time.monotonic())
                self.prev_step_scheduled_req_ids.discard(r.request_id)
                self.replay_index += 1
                forced = r.request_id
        full_budget = self.max_num_scheduled_tokens
        decodes = sum(
            r.num_computed_tokens >= r.num_prompt_tokens for r in self.running
        )
        block = self.cache_config.block_size
        if self.accounting == "hybrid" and decodes:
            caps = self.control["mixed_blocks"]
            slot = min(len(caps) - 1, (decodes - 1).bit_length())
            # When even a single aligned block exceeds the budget, splitting a
            # native batch repeats the same long stall across more decode steps.
            if caps[slot] is not None:
                self.max_num_scheduled_tokens = min(
                    full_budget, decodes + block * caps[slot]
                )
                self.running.sort(
                    key=lambda r: r.num_computed_tokens < r.num_prompt_tokens
                )
        self.step_budget = self.max_num_scheduled_tokens
        self.waiting_at_start = len(self.waiting) + len(self.skipped_waiting)
        try:
            if self.accounting in ("weighted_system", "profiled"):
                output = super().schedule()
            else:
                output = Scheduler.schedule(self)
        finally:
            self.max_num_scheduled_tokens = full_budget
            for request in reversed(self.deferred):
                self.skipped_waiting.prepend_request(request)
        if forced is not None:
            output.preempted_req_ids.add(forced)
        self.evictions = [
            old[rid] for rid in output.preempted_req_ids or () if rid in old
        ]
        self.measured = []
        for rid, size in output.num_scheduled_tokens.items():
            r = self.requests[rid]
            before = r.num_computed_tokens - size
            label = r.sampling_params.extra_args["logical_request_id"]
            self.measured.append(
                [label, before, size, r.num_prompt_tokens, max(0, r.num_cached_tokens)]
            )
        self.t0 = time.perf_counter()
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        completed = time.perf_counter()
        duration = completed - self.t0
        if self.accounting in ("weighted_system", "profiled"):
            output = super().update_from_output(scheduler_output, model_runner_output)
        else:
            output = Scheduler.update_from_output(
                self, scheduler_output, model_runner_output
            )
        if self.measured:
            event = dict(
                step=self.step_number,
                duration=duration,
                completed_at=completed,
                work=self.measured,
                conflicts=self.conflicts,
                bypassed=len(self.deferred),
                preemptions=len(scheduler_output.preempted_req_ids or ()),
                cuts=self.evictions,
                token_budget=self.step_budget,
                slot_limit=self.max_num_running_reqs,
                waiting_at_start=self.waiting_at_start,
            )
            restored = {
                req.sampling_params.extra_args["logical_request_id"]: req.num_computed_tokens
                for req in scheduler_output.scheduled_new_reqs
                if req.sampling_params.extra_args.get("restore_checkpoint")
            }
            if restored:
                event["checkpoint_restores"] = restored
            with (self.directory / self.control["log"]).open("a") as f:
                f.write(json.dumps(event, separators=(",", ":")) + "\n")
            self.step_number += 1
            self.publish_state()
        return output

    def publish_state(self):
        # Group IDs distinguish attention pages from the recurrent checkpoint for a prefix.
        pool = self.kv_cache_manager.block_pool
        per_group = [set() for _ in self.managers]
        for key in pool.cached_block_hash_to_block._cache:
            per_group[get_group_id(key)].add(get_block_hash(key).hex())
        full = set.intersection(
            *(v for i, v in enumerate(per_group) if i not in self.mamba_groups)
        )
        recurrent = set.intersection(*(per_group[i] for i in self.mamba_groups))
        state = dict(
            full=sorted(full),
            recurrent=sorted(recurrent),
            block=self.cache_config.block_size,
        )
        path = self.directory / "prefix.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, separators=(",", ":")))
        temp.replace(path)
