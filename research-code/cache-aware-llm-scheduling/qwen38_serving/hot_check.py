"""Materialize a natural-language prefix and compare each continuation cold and restored."""

import argparse
import json
from pathlib import Path
from hot_scheduler import CheckpointScheduler
from recovery_check import RecoveryScheduler
from runtime import control, engine_args, seed_costs


def config(model, directory):
    args = engine_args(model, directory, seed_costs())
    args.update(
        worker_cls="hot_worker.CheckpointWorker",
        scheduler_cls="hot_scheduler.CheckpointScheduler",
    )
    return args


def main():
    from vllm import LLM, SamplingParams
    from correctness import prompts
    import numpy as np
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    args.out.mkdir()
    control(args.out, "fcfs", "steps.jsonl", [None] * 6)
    cfg = config(args.model, args.out)
    cfg.update(
        scheduler_cls="hot_check.CheckpointRecovery", enforce_eager=not args.graph
    )
    if args.graph:
        cfg["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
    llm = LLM(**cfg)
    base, branch, _ = prompts(args.model)

    def generate(rows, extra, limit):
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=limit,
                ignore_eos=True,
                logprobs=5,
                detokenize=False,
                extra_args={
                    "logical_request_id": ("producer" if i == 0 else str(i)),
                    "fair_user": "control",
                    **extra,
                },
            )
            for i in range(len(rows))
        ]
        return llm.generate(
            [{"prompt_token_ids": p} for p in rows], params, use_tqdm=False
        )

    records = []
    for length in (512, 1536, 3072):
        prefix = (base[:1536] * 2)[:length]
        suffix = [base[1536:], branch[1536:], (branch[600:1536] + base[1536:]) * 2]
        rows = [prefix + s for s in suffix]
        assert llm.llm_engine.reset_prefix_cache()
        cold = generate(rows, {"logit_path": str(args.out / f"cold-{length}")}, 6)
        assert llm.llm_engine.reset_prefix_cache()
        generate([prefix], {"capture_checkpoint": "natural"}, 1)
        status = llm.collective_rpc("checkpoint_io", args=("status",))
        assert all(
            x["key"] == ("natural", length) or x["key"] == ["natural", length]
            for x in status
        ), status
        assert llm.llm_engine.reset_prefix_cache()
        warm = generate(
            rows,
            {
                "checkpoint_key": "natural",
                "checkpoint_tokens": length,
                "logit_path": str(args.out / f"restored-{length}"),
            },
            6,
        )
        deltas = []
        for ref, got in zip(cold, warm):
            assert got.num_cached_tokens == length, (got.num_cached_tokens, length)
            a, b = ref.outputs[0], got.outputs[0]
            assert list(a.token_ids) == list(b.token_ids), (a.token_ids, b.token_ids)
            deltas.extend(
                abs(x[t].logprob - y[t].logprob)
                for t, x, y in zip(a.token_ids, a.logprobs, b.logprobs)
            )
        logits = []
        for label in ("producer", "1", "2"):
            ref = torch.load(args.out / f"cold-{length}-{label}.pt", weights_only=True)
            got = torch.load(
                args.out / f"restored-{length}-{label}.pt", weights_only=True
            )
            if not torch.isfinite(ref).equal(torch.isfinite(got)):
                raise ValueError("nonfinite logit mask differs")
            valid = torch.isfinite(ref)
            difference = (ref[valid] - got[valid]).abs()
            logits.append(
                dict(
                    vocab=int(valid.sum()),
                    max_abs=float(difference.max()),
                    mean_abs=float(difference.mean()),
                    relative_l2=float(difference.norm() / ref[valid].norm()),
                )
            )
            assert ref.argmax() == got.argmax()
        assert llm.llm_engine.reset_prefix_cache()
        control(args.out, "recovery", f"recovery-{length}.jsonl", [None] * 6)
        recovered = generate(
            rows, {"checkpoint_key": "natural", "checkpoint_tokens": length}, 6
        )
        recovery_ids = [list(x.outputs[0].token_ids) for x in recovered]
        (args.out / f"recovered-{length}.json").write_text(
            json.dumps(
                dict(
                    cold=[list(x.outputs[0].token_ids) for x in cold],
                    recovered=recovery_ids,
                )
            )
        )
        assert recovery_ids == [list(x.outputs[0].token_ids) for x in cold]
        forced = sum(
            json.loads(s)["preemptions"]
            for s in (args.out / f"recovery-{length}.jsonl").read_text().splitlines()
        )
        assert forced == 1
        control(args.out, "fcfs", "steps.jsonl", [None] * 6)
        assert llm.llm_engine.reset_prefix_cache()
        aligned = generate(
            [rows[0]],
            {"reference_cut": length, "logit_path": str(args.out / f"split-{length}")},
            1,
        )
        assert llm.llm_engine.reset_prefix_cache()
        resident = generate(
            [rows[0]],
            {
                "checkpoint_key": "natural",
                "checkpoint_tokens": length,
                "logit_path": str(args.out / f"single-{length}"),
            },
            1,
        )
        ref = torch.load(args.out / f"split-{length}-producer.pt", weights_only=True)
        got = torch.load(args.out / f"single-{length}-producer.pt", weights_only=True)
        assert list(aligned[0].outputs[0].token_ids) == list(
            resident[0].outputs[0].token_ids
        )
        delta = (ref - got).abs()
        matched = dict(
            max_abs=float(delta.max()),
            mean_abs=float(delta.mean()),
            bitwise_equal=bool(torch.equal(ref, got)),
        )
        assert matched["bitwise_equal"], matched
        records.append(
            dict(
                forced_preemptions=forced,
                first_token_logits=logits,
                matched_split_logits=matched,
                length=length,
                ranks=status,
                generated=[list(x.outputs[0].token_ids) for x in warm],
                max_selected_logprob_difference=float(np.max(deltas)),
            )
        )
        (args.out / "verified.json").write_text(json.dumps(records, indent=2) + "\n")
        print(records[-1], flush=True)


class CheckpointRecovery(RecoveryScheduler, CheckpointScheduler):
    def _mamba_block_aligned_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        cut = request.sampling_params.extra_args.get("reference_cut")
        if cut:
            start = request.num_computed_tokens + num_new_local_computed_tokens
            if start < cut:
                return min(cut - start, num_new_tokens)
            if start % self.cache_config.block_size:
                return min(
                    num_new_tokens,
                    self.cache_config.block_size - start % self.cache_config.block_size,
                )
        return super()._mamba_block_aligned_split(
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    def read_control(self):
        before = self.control_time if hasattr(self, "control_time") else None
        super().read_control()
        if before != self.control_time:
            self.interrupted = False


if __name__ == "__main__":
    main()
