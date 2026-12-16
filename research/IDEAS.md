# PEA research idea registry — append-only

Read AGENTS.md and GOALS.md first. The target remains the latest Kimi at highest reasoning, 1:1 capabilities, <=2 GB peak RAM, unrestricted local inference and official-service-equivalent speed. This file records hypotheses, not claims that they work. Preserve negative results, and re-open an idea only when new evidence warrants it.

| ID | Hypothesis | Status / next discriminating test |
|---|---|---|
| I01 | Extremely low-bit scalar or vector codebooks | Tested v02–04; quality failed. Reopen with materially different activation-aware training, not just smaller bit width. |
| I02 | Lossless byte entropy coding | v06 real slices: ~5.19% packed expert savings, inadequate. Study scale/zero patterns only if new evidence. |
| I03 | Shared cross-expert linear subspace | v07 real samples near isotropic, rank64 retained ~1.97% energy. Rejected as standalone. |
| I04 | Shared nonlinear functions, recurrent reuse, input-conditioned gates (FUSE) | v08/v10 failed quality despite parameter reductions. Reopen with real activation-based distillation, adaptive depth, matched compute. |
| I05 | Residual-guided neuron selection (PURSUIT) | v11 modest gains over baselines, quality failed. Could use as initialization for adaptive structured student, not claim equivalence. |
| I06 | Exact speculative verification and KV rollback (DELTA) | v09/v12 worked on small real models; no Kimi or hard total memory claim. Need official sampler and actual router-aware cost. |
| I07 | Prefix-tree verification (BRANCH) | v13 corrected: 24/24 seeded outputs exact, incremental loads worse. Explore reuse-aware tree only with measured route prediction and acceptance. |
| I08 | Learned executable programs (ALGORITHM) | v14 synthetic success with supplied library; v15 real naive retrieval failed (26/1319). Semantic program synthesis with independent heldout tasks, count interpreter/runtime. |
| I09 | Direct-packed SIMD, expert batching | v16–17 positive kernel evidence; not official Kimi arithmetic. v18 correct SiTU/MXFP8 test. Compare mature optimized reference. |
| I10 | Dynamic generated weights / hypernetwork (GENESIS) | Untested. Train on actual pretrained expert function outputs, evaluate heldout activations and all encoded generator+codes; require advantage at matched total bytes/compute. |
| I11 | Learned recurrent latent reasoner | Untested beyond v08 tied MLP. Adaptive recurrence with full-model teacher supervision, robust depth generalization and latency budget. |
| I12 | Certified approximate computation with exact fallback | Untested. Bound errors through logits, router top-k margins, and sampler decision; track fallback cost. Worst-case bounds may be loose and kill speed. |
| I13 | Exact routing / asynchronous prefetch / hot expert cache | Untested at full Kimi scale. Measure real traces, compare LRU vs oracle upper bound and predictor including memory/IO overhead. Never assume local reuse. |
| I14 | Direct disk layer-wise loading under total hard memory cap | Partial subsystem tests; need cgroup incl page cache and cold physical reads, KV, all buffers, exact generation. External storage explicitly separate. |
| I15 | Context state compression / hybrid attention and sparse index | Untested. Implement pinned model's KDA/MLA/DSA path, measure long-context cache size and reference equivalence; never silently shorten max context. |
| I16 | Full-model semantic distillation and tool/program controller | Untested at representative capability scale. Compare direct student vs tool-augmented student using independent coding/reasoning/instruction tasks, include external dependencies and total memory. |
| I17 | Official native precision kernel via integer block dot | v18 local fixture exact against own scalar reference; real cases pending. Must independently verify scale policy, BF16 intermediate and official runtime. |
| I18 | Specialized hardware / parallel I/O | Untested; disclose hardware cost and RAM/VRAM. This is a conditional external-storage route, not evidence for commodity resident checkpoint. |

Priority: first complete v18 correct precision and an independent reference; then route/cache trace and memory cap. Compact branch: run a trained semantic program generator/direct baseline on real heldout data, or an activation-aware full-model student experiment. Require quantitative gates, not merely new names. No unbounded resource consumption, no hidden API dependence, no fabricated results. New ideas must include falsifiable tests and costs.


## PEA-021 update
I10 GENESIS: learned shared input and output bases with expert-specific nonlinear latent cores, fit to full outputs of four actual Kimi experts, not weights. Matched-budget independent SiTU controls; test width 1,8,32, dev-selected checkpoints, independent IID and scale-shifted test. Synthetic Gaussian inputs only; actual token activation data is the next gate. Reopen only if heldout error improves substantially versus controls and byte overhead remains acceptable. A width-1 candidate approaches ~800x expert-only storage compression but cannot meet full-model budget by itself. New experiment source committed, measured result pending.
I19: Measure empirical output-space rank and error conditioned on genuine router-selected hidden states; estimate a lower bound for linear output bottlenecks, not a universal information bound. Compare random vs actual routed activations; reserve independent prompts and rare-route categories. If output energy is high rank, investigate nonlinear output decoding or keep exact teacher fallback, disclosing storage and speed.


## PEA-022 update
I10 GENESIS: PEA-021 completed; best mean held-out error .990789 (zero predictor 1.0), fails all tested budgets. Do not repeat the same design without materially different supervision/activation distribution or optimization. Exact ZIP archived.
I19: actual text-token expert-output geometry and routing trace experiment PEA-022 launched on pinned small pretrained MoE. Evaluate held-out affine projection floors, domain shift, and LRU vs equal-size offline Belady with bypass. If low-rank error remains high, linear bottleneck is not promising; if low, train an actual input-conditioned predictor and compare matched bytes, including basis. Separate route reuse from actual physical IO. Need actual Kimi hidden states to draw model-specific conclusions.
I20: conditional residual computation with learned sparse nonlinear decoder, train on genuine hidden states and compare teacher-output approximation, downstream KL and full-model performance, including fallback cost. Untested; do not build until I19 evidence warrants it.


## PEA-023 update
I19: real small-model heldout affine projection rank32 relative L2 .466 IID/.599 shifted, rank256 .140/.198; substantial errors remain even with oracle test output access. I21: activation-conditioned output bases + joint gate/up factorization at matched maximum parameter budgets across all experts; test actual next-token CE/KL, FP16 storage and shifted domain. Source committed, results pending. I13: whole-expert persistent cache capacity bound <=7.68% savings for ordinary Kimi decode under 2GB; prioritize compressed/generated computation or cross-token reuse rather than ordinary caching. See RESULTS.md for assumptions.


## PEA-024 update
I21: original factorization run failed in dataset collection, not quality. Corrected split and rerun; results pending.
I22: full-model student with depth-conditioned shared recurrent transformer, teacher lexical projection initialization, output-only distillation (top-k plus tail supervision), matched-width and matched-core-parameter controls, independent heldout evaluation. Test no teacher dependence at inference, full-vocab KL, complete serialized weights, and extra computation required by wider tied block. PEA-024 source committed; no quality results yet. A finite experiment cannot establish exact equivalence on all inputs. See RESULTS.md and HANDOFF.md.


## PEA-025 update
I21: activation-aware/joint rank64 factors outperform weight SVD greatly but fail quality (IID PPL 19.63 vs 11.39; shifted 511.91 vs 51.22). I22: recurrent core sharing saves 75% of core parameters but only 3.44% of whole student, weak quality under short training. I23: single learned vocabulary-code matrix with separate read/write transforms, rank32/64/96 vs separate embeddings/head, identical recurrent core and mixed-domain supervision; PEA-025 running. Measure all weights and full-vocab probabilities. I24: independent end-to-end acceptance protocol in research/ACCEPTANCE.md, including actual reference latency, strict combined memory cap and all-capability tests. No finite suite proves universal equality.


## PEA-026 update
I23: shared rank32 vocabulary student 5.60x smaller weight archive than separate student, modest additional loss versus weak student but all fail teacher quality. I25: standalone recurrent cached decoder with shared token-code representation and separate depth KV state; random-weight independent torch tests passed, trained checkpoint verification pending. Use actual trained checkpoints, clean memory measurement and realistic quality gates before further claims. No extrapolation to Kimi.


## PEA-027 update
I25: trained standalone NumPy inference verified, 48/48 reference argmax, 2920.5 t/s short-context token-ID decoding, quality fails. Local virtual-cap reproduction documented including 3 allocation failures. I26: training-only intermediate teacher-state supervision projected into shared lexical space, cosine loss with identical architecture and no added deployed parameters; PEA-027 controlled test launched, results pending. Alignment may not preserve needed task information; require full-vocab metrics and real free-generation evaluation. Future: stronger established student baseline and representative Kimi teacher activation traces. No complete objective achieved.
