"""Fit serving and baseline accounting costs on disjoint calibration windows."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls


def fit(directories):
    block = 1536
    matrix, durations, physical, contexts = [], [], [], []
    for directory in directories:
        for line in (Path(directory) / "steps.jsonl").read_text().splitlines():
            b = json.loads(line)
            p = sum(
                min(q, max(0, length - start)) for _, start, q, length, _ in b["work"]
            )
            d = sum(q for _, _, q, _, _ in b["work"]) - p
            prefix_pairs = 0
            for _, start, q, length, _ in b["work"]:
                prefill = min(q, max(0, length - start))
                prefix_pairs += prefill * start + prefill * (prefill + 1) / 2
                if prefill:
                    contexts.append(start)
            matrix.append([1.0, p, d, p * d / block, prefix_pairs])
            pairs = sum(q * start + q * (q + 1) / 2 for _, start, q, _, _ in b["work"])
            physical.append([1.0, p + d, pairs, d])
            durations.append(b["duration"])
    x, y = np.asarray(matrix), np.asarray(durations)
    if x.ndim != 2 or len(y) < 4 or np.linalg.matrix_rank(x) < 4:
        raise ValueError("calibration lacks prefill, decode or mixed batches")

    def coefficients(matrix):
        features = np.asarray(matrix)
        scale = np.maximum(1.0, np.linalg.norm(features, axis=0))
        return (nnls(features / scale, y)[0] / scale).tolist()

    coeff = coefficients(x)
    accounting = dict(
        coefficients=dict(
            zip(
                ("launch_ms", "token_ms", "attention_pair_ms", "decode_token_ms"),
                (1000 * v for v in coefficients(physical)),
            )
        ),
        profiled_coefficients=dict(
            zip(
                ("prefill_ms", "decode_ms"), (1000 * v for v in coefficients(x[:, 1:3]))
            )
        ),
    )

    dec = x[:, 2] > 0
    # The budget is measured on decode-containing baseline steps, including their prefill interference.
    deadline = float(np.percentile(y[dec], 95))
    context = float(np.percentile(contexts, 95))
    caps = []
    for n in [1, 2, 4, 8, 16, 32]:
        feasible = [
            k
            for k in range(1, 9)
            if np.dot(
                [1, k * block, n, k * n, k * block * (context + (block + 1) / 2)], coeff
            )
            <= deadline
        ]
        caps.append(max(feasible, default=None))
    return dict(
        block=block,
        accounting=accounting,
        launch_s=coeff[0],
        prefill_s=coeff[1],
        decode_s=coeff[2],
        mixed_s=coeff[3],
        pair_s=coeff[4],
        mixed_blocks=caps,
        affinity_slack=2,
        calibration_batches=len(y),
        mixed_budget_s=deadline,
    )
