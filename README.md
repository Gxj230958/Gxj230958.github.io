# gxj230958.github.io

Personal homepage of Xingjian Guo, built with [Hugo](https://gohugo.io) (no
external theme — layouts and CSS in this repository, styled after the Minimal
Light academic theme). Deployed to GitHub Pages via GitHub Actions (build type:
workflow).

## Structure

- `content/_index.md` — About Me text
- `content/research/*.md` — the independent research projects (home shows a scientific cover, title and abstract; each file is a detail page with bullets and Code/Report/PR links)
- `content/internship/*.md` — internship entries, including Layout-aware MoE
  Training with its visual report at `/projects/moe-training-ascend/`
- `layouts/` — baseof, home (`index.html`), `single.html`, `list.html`,
  `partials/sidebar.html`
- `static/css/` — fonts (Crimson Pro, Ubuntu Mono) and site styles
- `static/img/avatar.jpg`, `static/covers/*.svg`, `static/favicon.svg`

## Local preview

```
hugo serve
# then open http://localhost:1313
```

## Deploy

Push to `main`; the `Deploy Hugo site to Pages` workflow builds `./public`
and publishes <https://gxj230958.github.io/>.

## Project covers

Select a figure to view its SVG at full size.

| TritonMigrationBench | Cache-aware LLM scheduling |
| :---: | :---: |
| [![Kernel migration and device validation](static/covers/triton-migration-bench.svg)](static/covers/triton-migration-bench.svg) | [![Prefix routing and first-token latency](static/covers/cache-aware-llm-scheduling.svg)](static/covers/cache-aware-llm-scheduling.svg) |
| **Layout-aware MoE training** | **Rank-local weight updates** |
| [![Grouped input gradients](static/covers/layout-aware-moe-training.svg)](static/covers/layout-aware-moe-training.svg) | [![Rank-local QKV shards](static/covers/rank-local-updates.svg)](static/covers/rank-local-updates.svg) |
| **DeepSpeed CPU Adam** | **Streaming Flash-KMeans** |
| [![Worker schedules with and without the GIL](static/covers/deepspeed-cpu-adam.svg)](static/covers/deepspeed-cpu-adam.svg) | [![Cluster assignment and center update](static/covers/ascend-flash-kmeans.svg)](static/covers/ascend-flash-kmeans.svg) |
