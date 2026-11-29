#set document(title: "Rank-Local Online Weight Updates on Ascend", author: "Xingjian Guo", keywords: ("HCCL", "tensor parallelism", "online weight updates"))
#set page(paper: "us-letter", margin: (x: 0.82in, top: 0.72in, bottom: 0.67in),
  footer: context [#text(size: 8pt, fill: rgb("#506779"))[Xingjian Guo  /  Online weight updates] #h(1fr) #counter(page).display("1")])
#set text(font: "Libertinus Serif", size: 11pt, fill: rgb("#1c303a"), lang: "en")
#set par(leading: .52em)
#let navy = rgb("#203d50")
#let teal = rgb("#00766c")
#let section(t) = [#v(6pt, weak: true)#text(size: 17pt, weight: "bold", fill: navy)[#t]#v(2pt, weak:true)]
#let sub(t) = [#v(4pt, weak: true)#text(size: 12.5pt, weight: "bold", fill: navy)[#t]#v(1pt, weak:true)]
#let caption(t) = text(size: 9.3pt, fill: rgb("#3a505c"), t)
#show link: set text(fill: teal)
#set table(stroke: none, inset: (x: 6pt, y: 4pt), align: left)
#show table.cell.where(y:0): set text(weight:"bold",fill:navy)
#let rule = table.hline(stroke: .65pt + rgb("#9aacb0"))
#let headerline = line(length:100%, stroke:.7pt+rgb("#9aacb0"))
#let code = "https://github.com/Gxj230958/Gxj230958.github.io/tree/main/research-code/online-weight-updates"
#let project = "https://gxj230958.github.io/projects/online-weight-updates/"
#text(size: 10pt, fill:teal)[Ascend 910B2C  /  Systems research]
#v(5pt)
#text(size: 25pt, weight: "bold", fill:navy)[Rank-Local Online Weight Updates on Ascend]
#v(4pt)
Xingjian Guo #h(1fr) #link(code)[Research artifact]
#headerline

#sub[Abstract]
Online rollout workers must install a new policy while model weights and the serving cache remain resident. A bounded broadcast limits message size, but a receiver can still reconstruct a full tensor or receive bytes owned by other ranks. We use vLLM’s load plan to route checkpoint intervals into the live storage of their tensor-parallel owners, including disjoint pieces of fused projections. For Qwen3.8-27B on four inference NPUs, logical payload per receiver falls from 50.96 to 12.83 GiB. Across three same-device comparisons the median paired reduction in steady-state pause is 34.7%. On one inference NPU, in-place streaming increases the largest update-feasible hybrid-cache allocation from 40,277 to 54,954 tokens. On two inference NPUs with graph decode, changing transport alone increases 128-token rollout throughput from 224.80 to 237.64 tokens/s. Independent cold loads verify both policy versions. These measurements cover full weight publication and subsequent text generation on a single host.

#section[1. Map checkpoint intervals to the live model]
The #link("https://github.com/vllm-project/vllm-ascend/pull/21288")[bounded HCCL transport] lets a large incoming tensor span several messages. The receiver asks the model loader which source range supplies each live parameter view. For a row shard it can transfer contiguous bytes directly. A strided column shard is packed into a reusable sender slot on the same stream that issues the transfer. For a fused projection, each rank can own several disjoint row ranges. The route is eligible when the rank ranges jointly cover the input without overlap and their destinations have the expected contiguous BF16 layout. Remaining inputs use the bounded common broadcast.

#align(center)[#image("figures/gdn-route.svg", width: 94%)]
#caption[*Figure 1.* Four-way partition of the first Gated DeltaNet QKV input. Each color denotes a rank. The hatched intervals of rank 1 occupy bytes 5–10, 25–30 and 55–70 MiB from the start of the input. Their combined destination is 25 MiB. The shared path below is the residual across the full model.]

#pagebreak()
#section[2. Wall-clock pause under a full update]
A dedicated sender holds resident weights and drives separate two-rank HCCL communicators. TP2 uses two inference devices and TP4 uses four, in addition to the sender. The receiver can reuse the destination plan for subsequent updates. At TP2 the previous row-and-column method delivered 28.39 GiB per receiver. Routing multi-interval inputs reduces this to 25.54 GiB. At TP4, each rank receives 12.83 GiB including 0.125 GiB of common inputs. These are logical tensor payloads. Extra communicators reserve approximately 408 MiB per TP2 inference rank and 822 MiB on its sender.

#sub[Protocol]
The checkpoint contains 48 linear-attention layers and 16 full-attention layers. Each update sends 851 language and 333 vision tensors (54,713,457,120 bytes) in BF16. The default comparison uses eager execution, two 128 MiB slots, a 4 MiB routing threshold and 4 GiB of cache per inference rank. Prefix caching is disabled. The engine waits for outstanding requests, clears the old cache, applies the new policy and resumes. A session contributes the median of six complete updates after two warm-ups. Each pair uses the same physical devices, TP setting and cache allocation.

#align(center)[#image("figures/paired-pauses.svg", width: 98%)]
#caption[*Figure 2.* Each pair of bars shows the median update pause for the two transports on the same devices. Both panels use the same zero-based scale in seconds. Reductions in the panel titles are medians of within-pair changes.]

#sub[Choice of baseline]
Relative to bounded in-place broadcast, the four TP2 pairs shorten pauses by 22.1–23.2%, and the three TP4 pairs by 34.3–35.3%. The separate TP2 comparison against native per-weight loading gives 2.864 → 1.737 s (39.35%, 1.65×) in one pair. On the same three devices in a layout ablation, the original row-and-column method took 1.806 s and the segmented version 1.734 s.

First-use initialization changes the result for an infrequently updated worker. In the first TP4 pair, broadcast took 1.86 s on the first update and rank-local transfer took 4.42 s while creating the communication groups and routes. Repeated rank-local updates reached about 1.01 s. The steady-state comparison applies to a worker that receives many policy versions.

#pagebreak()
#section[3. Capacity boundary and rollout throughput]
#sub[Cache pressure]
With one inference NPU and one sender, each fresh process requests a fixed cache quota, installs the alternate policy, restores the original and resumes generation. The single-slot streaming policy uses a 64 MiB receive buffer. Both largest passing points repeated in independent workers with matching version probes.

#table(columns:(1.35fr,1fr,1fr,1.35fr),
  [TP1 receiver],[MiB / blocks],[Tokens at pass],[Next block (OOM)],rule,
  [Native per-weight],[6,608 / 118],[40,277],[40,618 tokens],
  [In-place stream],[9,016 / 161],[54,954],[55,296 tokens],rule)
The incremental allocation during the update falls from 2,435 to 67.4 MiB. Adding memory used during subsequent generation raises the streaming peak to 88.84 MiB. Streaming leaves room for 43 more blocks (2,408 MiB), equivalent to 14,677 additional tokens (+36.44%). The first native failure occurs allocating the full vocabulary tensor. The first streaming failure occurs creating the update communicator. Capacity is the engine’s aggregate hybrid-cache reservation. In a separate TP2 probe at 33,040 MiB per rank (402,773 reserved tokens), native loading encountered OOM and 64 MiB single-slot segmented transfer completed both switches.

#sub[End-to-end cost]
Each batch submits 16 concurrent 512-token prompts and performs a full policy update. Throughput divides the total number of emitted tokens by total wall time from pause through generation. Each TP2 session below includes four batches per output length. The same graph-local session appears in the first two comparisons.

#table(columns:(2.4fr,1fr,1fr),
 [TP2 comparison, baseline → rank-local],[128 tokens¹],[32 tokens¹],rule,
 [ACL Graph on both sides],[224.80 → 237.64],[97.65 → 108.03],
 [Eager broadcast vs. graph local, eager first],[125.87 → 237.64],[83.40 → 108.03],
 [Eager broadcast vs. graph local, graph first],[147.74 → 238.84],[81.24 → 108.42],rule)
#caption[¹ Generated tokens per request. Entries are complete-cycle output tokens/s.]
With graph execution held fixed, transport accounts for +5.71% at 128 output tokens and +10.63% at 32. ACL Graph also accelerates decode. In the combined 128-token comparison, median batch duration falls from 12.96 to 8.62 s and from 13.25 to 8.57 s across orders. The eager-first session includes a 26.36 s batch, raising the total rate ratio to 1.89×. The reverse order gives 1.62×.

In a separate TP4 eager comparison with all other study jobs finished, eight batches at each output length gave 180.99 → 188.72 tokens/s at 128 tokens and 108.36 → 121.66 at 32. The smaller generation workload spends a larger fraction of wall time installing weights.

#pagebreak()
#section[4. Correctness, transfer and limitations]
#sub[Reference policies]
Version A is the local Qwen3.8-27B checkpoint. Version B cyclically shifts the rows of the language output head by one. Both versions share unchanged sender storage and each publication transmits the complete active payload. Two-way switches on TP2 and TP4 compare all 1,040 live named parameters per rank byte for byte with independent cold loads. Addresses remain stable. Two fixed text prompts per version reproduce the cold greedy token sequences and selected-token log probabilities. A dedicated test overwrites sampled live embedding, attention, MLP and vision entries with NaNs before the first switch and verifies their restoration. TP2 graph mode passes the same test.

TP4 uses strict HCCL reductions and runs the two verification prompts serially. With default settings, independent cold loads of the same original weights had already produced different sequences on one probe. Timed batches still submit all 16 requests concurrently. Continuous batches can produce different long sequences even within a single version under full broadcast. All measured batches, including slow batches, enter the throughput totals.

#sub[Evidence from the Qwen2.5-7B study]
In a single-rank profiling experiment, direct receive cut receiver copy activity from roughly 31 to 4 ms. Since much of that copying already overlapped communication, the median update pause stayed near 870 ms. This observation motivated changing the bytes sent to each rank. Across five two-rank sessions on the smaller model, row-and-column routing reduced the matched pause by 22.8%. Both directions between the public Base and Instruct checkpoints matched independently initialized workers. The #link(project+"qwen25-7b-report.pdf")[Qwen2.5-7B supplement] gives the device traces, controls and capacity sweep.

#sub[Measurement scope and reproduction]
The experiments use a single host with 64 GiB Ascend 910B2C devices, CANN/HCOMM 9.2.1, PyTorch 2.10.0 and torch_npu 2.10.0.post4. The engine permits 32 sequences with a per-request limit of 2,048 tokens. Speculative decoding is disabled. The 15 inactive multi-token-prediction tensors are excluded. Vision parameters participate in transfer and validation, while the workload uses text. Training, sustained arrivals, multi-host communication and generation at the capacity frontier were outside the workload.

The #link(code)[implementation] contains the experiment entry point, runtime patches, plotting source and paired-session reducer. The #link(project+"study.zip")[code and measurement archive] includes session observations, capacity endpoints, version probes and the Qwen2.5 control tables. Physical pairings, sample counts and warm-ups are recorded with the measured values.
