"""Inject one observed-style preemption into the natural-language correctness run."""

import time
from scheduler import HybridScheduler


class RecoveryScheduler(HybridScheduler):
    def schedule(self):
        victim = None
        if self.accounting == "recovery" and not getattr(self, "interrupted", False):
            for request in list(self.running):
                if (
                    request.sampling_params.extra_args["logical_request_id"]
                    == "producer"
                    and request.num_computed_tokens > request.num_prompt_tokens
                ):
                    self.running.remove(request)
                    self._preempt_request(request, time.monotonic())
                    self.prev_step_scheduled_req_ids.discard(request.request_id)
                    self.interrupted = True
                    victim = request.request_id
                    break
        output = super().schedule()
        if victim is not None:
            output.preempted_req_ids.add(victim)
        return output
