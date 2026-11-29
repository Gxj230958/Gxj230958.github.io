"""Verify actual 27B decoding and the same-step recurrent-prefix conflict."""

import argparse
import json
from pathlib import Path

from runtime import control, engine_args, seed_costs


def main():
    from correctness import prompts as make_prompts
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prompts = make_prompts(args.model)
    labels = ["producer", "follower", "independent"]
    caps = [8] * 5
    control(args.output, "fcfs", "fcfs.jsonl", caps)
    config = engine_args(args.model, args.output, seed_costs(), seqs=16)
    config["scheduler_cls"] = "recovery_check.RecoveryScheduler"
    engine = LLM(**config)

    def run():
        return [
            list(o.outputs[0].token_ids)
            for o in engine.generate(
                [dict(prompt_token_ids=p) for p in prompts],
                [
                    SamplingParams(
                        temperature=0,
                        detokenize=False,
                        max_tokens=6,
                        ignore_eos=True,
                        extra_args=dict(logical_request_id=label, fair_user=label),
                    )
                    for label in labels
                ],
                use_tqdm=False,
            )
        ]

    all_runs = {}
    for mode in ("fcfs", "hybrid"):
        control(args.output, mode, mode + ".jsonl", caps)
        assert engine.llm_engine.reset_prefix_cache()
        ids = run()
        cold = [
            json.loads(line)
            for line in (args.output / (mode + ".jsonl")).read_text().splitlines()
        ]
        warm = run()
        all_runs[mode] = dict(
            ids=ids,
            warm_ids=warm,
            first_step=[w[0] for w in cold[0]["work"]],
            conflicts=sum(b["conflicts"] for b in cold),
            bypassed=sum(b["bypassed"] for b in cold),
        )
    control(args.output, "recovery", "recovery.jsonl", caps)
    assert engine.llm_engine.reset_prefix_cache()
    recovered = run()
    replay_steps = [
        json.loads(s) for s in (args.output / "recovery.jsonl").read_text().splitlines()
    ]
    assert (
        sum(b["preemptions"] for b in replay_steps) == 1
        and recovered == all_runs["fcfs"]["ids"]
    )
    (args.output / "recovery-output.json").write_text(json.dumps(recovered) + "\n")
    for incumbent in ("profiled", "weighted_system"):
        control(
            args.output, incumbent, incumbent + ".jsonl", caps, accounting=seed_costs()
        )
        assert engine.llm_engine.reset_prefix_cache()
        reference = run()
        assert reference == all_runs["fcfs"]["ids"]
        (args.output / (incumbent + "-output.json")).write_text(
            json.dumps(reference) + "\n"
        )
    (args.output / "outcome.json").write_text(json.dumps(all_runs, indent=2) + "\n")
    assert all_runs["hybrid"]["ids"] == all_runs["fcfs"]["ids"]
    assert all(r["ids"] == r["warm_ids"] for r in all_runs.values())
    assert "independent" not in all_runs["fcfs"]["first_step"]
    assert (
        "independent" in all_runs["hybrid"]["first_step"]
        and all_runs["hybrid"]["bypassed"] > 0
    )
    print(json.dumps(all_runs, indent=2))


if __name__ == "__main__":
    main()
