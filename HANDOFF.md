# Read this first — 2026-12-15

## Goal and status
User wants Kimi K3.1 Pro-level intelligence, ~2 GB RAM, local unlimited usage without per-token fees. No frontier-equivalent artifact exists. Kimi's official checkpoint is MXFP4 and 2.8T parameters. Source: https://huggingface.co/moonshotai/Kimi-K3.1-Pro. Treat model-card dimensions as provisional until pinning the revision and verifying config.

## Completed
- v01: 276 synthetic expert trials, 69 trained digit MoE trials, 45 distillation evaluations (390 total). All source and rows in experiments/v01. Prior peak 274 MiB streaming test used synthetic expert weights only; not end-to-end Kimi.
- v02: 39 evaluations across three independently trained tiny causal transformers, seeds 7,19,41, held-out modular sequence pairs. Source, raw results and stdout in experiments/v02. This is synthetic language, not a real language-model benchmark.
- 483 toy evaluation rows total (+13 pretrained evaluation rows, 108 real-byte codec evaluations; do not pool disparate measures), including baseline/repeated checkpoint evaluations, not 429 independent studies.
- All ten experiment source/result/log blobs match locally computed Git blob hashes (normalized text line endings). No teacher checkpoint produced.

- v04: 54 further evaluations of teacher-output-trained shared 16-entry dictionaries, with fixed versus dynamically reassigned codes. Exact serialized MLP size held constant; dynamic assignments improved accuracy but still failed the quality gate. See experiments/v04.

- v05: native-format synthetic disk streaming, 2.11B weights, 99 MiB peak process RSS under 512 MiB virtual cap. v06 real checkpoint byte screening completed; v03 pretrained screening completed. Both original artifacts recovered from Actions run 49689494083 and data archived. v07 real expert structure probe written and synthetic self-test passed; actual Kimi expert runs completed.

## Most important result
v01 learned low-rank distillation had promising toy classification accuracy; v02 shared block codebook did not meet the quality requirement. v04 dynamic code reassignment and distillation improved the block-4 mean from 58.19% to 72.64% without adding serialized bytes, but the teacher achieved 81.60% and the 4-bit baseline 82.22%. It is not a breakthrough. See RESEARCH_PROTOCOL.md and research/RESULTS.md.

## Blocker
Sandbox has ~30 GB storage; Hugging Face downloads fail DNS, including a small pretrained test model. Web access verifies metadata, not weight bytes. Do not rerun toy tests indefinitely or describe them as Kimi. Run the v03 harness on a network-enabled machine with actual pretrained weights. Then obtain a bounded subset of actual Kimi tensors, pin revision, verify MXFP4 layout, and measure spectra/entropy/reconstruction. Do not download the full 1.56 TB model without checking resources.

## Next action (in order)
0. Read research/DELTA_FUSE.md. Treat DELTA as exact external-storage track and FUSE as compact learned-function track. Check new workflow, inspect failures and archive raw outputs. Real Kimi inference and 2GB end-to-end measurement remain unachieved.
1. v07 completed: 9 cases, rank64 shared basis retains ~1.97% of sampled weight energy and ~99.13% relative output error. Raw ZIP archived. Pivot to learned functions. v08 completed: tied PPL 22.888 vs independent 35.230, recurrent 23.953, teacher 2.527. All fail quality; exact artifact archived. v09 DELTA synthetic exact greedy experiment completed (84 rows, 84/84 exact, best 16.3% fewer logical reads, no speedup). v09 real dense offload test and v10 FUSE conditional shared bank workflow authored; inspect run and preserve artifacts. Official Kimi decoder layout still needs independent verification.
2. Extend the implemented v04 teacher-output-aware codes with activation/Hessian weighting, learned scales, residual allocation, larger codebooks at matched byte budgets, and evaluation on real pretrained models. Do not repeatedly tune on the same toy test split; reserve a new final evaluation split.
3. Expand to small open MoE with actual expert tensors; assess router-conditioned outputs, rare experts, activation shifts and cross-layer sharing. Compare with strong baselines.
4. Separately build exact disk-streaming engine with strict RAM limit, including KV cache and OS memory accounting. This can preserve quality but needs large SSD and may be prohibitively slow.
5. Only scale methods that pass preregistered quality gates. Keep failed methods and write each run to the ledger.

Resume prompt for another chat: "Continue PEA from https://github.com/TateLyman/pea. Read HANDOFF.md, RESEARCH_PROTOCOL.md, research/RESULTS.md and the actual experiment files. Run the next unfinished experiment, preserve every configuration/result/failure, and update HANDOFF.md. Do not claim Kimi equivalence until verified."

## Standing research mandate (user confirmed)
Architecture is not sacred: we may redesign tokenization, attention, expert routing, weight representation, recurrent computation, inference kernels, training/distillation, memory and retrieval if evidence supports it. Explore multiple falsifiable approaches rather than restricting PEA to conventional quantization. Keep the original quality, local/no per-token fee and approximately 2 GB peak-RAM targets; disclose all extra storage, computation, hardware and training costs. Do not equate a narrow benchmark or reconstruction with general Kimi equivalence. No guarantee of feasibility; preserve negative findings and update this handoff after each research stage.

## Latest verified checkpoint — PEA-011
DELTA real test passed 20/20 exact greedy outputs on small dense pretrained model (best 39.6% fewer logical loads, 1.60x measured wall-time speedup, peak process RSS 1062.5 MiB including setup). FUSE conditional PPL 38.39 vs tied 40.80 vs original 5.78, fails quality. Original workflow artifacts archived as .zip.b64 with SHA-256 in ledger. PEA-PURSUIT source and 36 synthetic selftest rows committed; real checkpoint run 49693706474 pending. Read this run first on resume; archive artifacts or failure logs, then decide whether to continue pursuit or pivot. Exact external-storage branch needs actual MoE, real physical I/O and hard memory cap. Compact branch needs genuine full-model quality and byte accounting; no Kimi compressed checkpoint exists. Do not confuse the two targets.

## Latest checkpoint — PEA-012
PURSUIT completed, fails quality (best PPL 14.38 vs teacher 2.42), original artifact permanently archived. Local sampling law check passed 12 cases / 1.2M draws. New real MoE experiment with incremental KV cache rollback, greedy and stochastic verification, logical expert loads and physical process-attributed I/O counters: workflow .github/workflows/pea-012.yml, push commit 9ed9f366ae52815ca977d2c308274b79ac7d978a. Fetch its run/artifacts first. Inspect failures and prefix consistency before interpreting speed. Read research/PEA_012.md for math and speed constraints. No actual Kimi max inference yet. User requests no quality diminution, ~2GB RAM, maximum attainable speed and unlimited local usage; do not silently replace this with greedy-only or MLP-only tests. Record target hardware bandwidth/context and actual peak system RAM. Next: independently verify official MXFP4/MXFP8 layout and real MoE runner, hard-limit total runtime memory, then scale native Kimi expert kernels/attention/cache. Compact track remains unproven.
