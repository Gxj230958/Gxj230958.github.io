# Project detail figures

The six project pages use the `study` layout. The `study-figure` shortcode takes
an SVG basename, alt text and a caption. Hugo fingerprints the SVG files in
`assets/figures/` and links each figure to its full-size version.

Seven method diagrams are editable directly in SVG. The other twelve figures
are measurement plots. To rebuild them, run this from the repository root.

```sh
python3 artifacts/project-figures/plot.py
```

The script uses only the Python standard library. The checked-in SVGs let
GitHub Pages build the site with Hugo alone.

| Project | Measurement sources |
| --- | --- |
| TritonMigrationBench | [Task outcomes](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/scripts/internal/evidence/streaming-evaluation-2026-10-10/task-results.md) and [streaming experiments](https://github.com/Gxj230958/TritonMigrationBench/blob/0c9972f739af04deba8d4a92638cc7b3001a0db8/docs/experiments/streaming-evaluation-2026-10-10.md) |
| Cache-aware scheduling | [Checkpoint transfer and serving CSVs](../../research-code/cache-aware-llm-scheduling/measurements/) |
| MoE training | [Task traces and actor results](../moe-branch-rounding/analysis/) and [full-patch measurements](../../content/internship/layout-aware-moe-training/index.md) |
| Weight updates | [Qwen3.8-27B sessions and cache limits](../../research-code/online-weight-updates/qwen38-27b/results.json) |
| CPU Adam | [Paired training medians](https://github.com/Gxj230958/numa-optimizer-offload/blob/main/results/cpu_adam_comparison/summary.json) |
| Flash-KMeans | [Complete iterations and Wan features](https://github.com/Gxj230958/ascend-flash-kmeans/blob/main/research/REPORT.md) |

The script reads local CSV and JSON measurements. It includes the summary
values for external experiments and for results reported directly in the
articles. Recheck these values against their sources when updating results.
