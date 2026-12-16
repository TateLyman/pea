# Results ledger — 2026-12-15

PEA-001: source + raw data in experiments/v01. 276 synthetic expert evaluations, 69 digit MoE evaluations and 45 distillation evaluations. Previous toy rank-8 result reported 97.11% versus 97.48% baseline on digits; estimated 7.9 KB vs ~400 KB FP32. These results do not imply near-identical language capability or measured packed RAM. Synthetic shared subspaces were deliberately constructed, not measured Kimi structure. Disk-stream test was synthetic; source preserved.

PEA-002: experiments/v02/experiment.py; 39 evaluations. CPU environment Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, sklearn 1.8.0, scipy 1.17.0. Three seeds. Train 192 distinct (start, step) modular sequence pairs, held out 48 distinct pairs; these may still share local subsequences. Teacher trained 200 updates. Evaluate accuracy after first ambiguous prediction, CE and KL over all next-token positions, teacher argmax agreement. MLPs only; fixed 59,072 bytes of other weights. No full compressed runtime or model-file serialization, only actual uncompressed NPZ byte counts of MLP encodings + raw fixed weight counts.

Mean across seeds:
method | MLP bytes | total estimated weight bytes | accuracy | CE | teacher KL | teacher agreement
FP32 | 49152 | 108224 | .8160 | 1.0974 | ~0 | 1
scalar1 | 7854 | 66926 | .1111 | 4.6773 | 3.9239 | .1263
scalar2 | 9390 | 68462 | .6708 | 1.5117 | .4752 | .6938
scalar4 | 12462 | 71534 | .8222 | 1.1003 | .0171 | .9501
scalar8 | 18606 | 77678 | .8167 | 1.0966 | .0001 | .9924
SBDR block4 K16 no residual | 5214 | 64286 | .5819 | 1.7416 | .7988 | .6111
SBDR block4 K16 .005 residual | 5574 | 64646 | .5986 | 1.7050 | .7495 | .6256
SBDR block8 K16 no residual | 4702 | 63774 | .4264 | 2.1834 | 1.2922 | .4495
SBDR block8 K16 .005 residual | 5062 | 64134 | .4451 | 2.1537 | 1.2541 | .4684
SBDR block8 K256 no residual | 13150 | 72222 | .7153 | 1.3929 | .3573 | .7525
SBDR block8 K256 .005 residual | 13510 | 72582 | .7326 | 1.3704 | .3292 | .7702
SBDR block16 K16 no residual | 4830 | 63902 | .3896 | 2.3704 | 1.4826 | .4097
SBDR block16 K16 .005 residual | 5190 | 64262 | .3924 | 2.3503 | 1.4553 | .4167

Decision: SBDR fails quality gate. 4-bit baseline outperforms the higher-storage K256 variant. NPZ overhead is substantial at toy scale; don't extrapolate these bpp results to Kimi. Need activation-aware and distillation-aware training with equal-byte controls. The 4-bit baseline's slightly higher task accuracy is not proof of greater general intelligence.

PEA-003: pretrained harness authored, not yet executed because downloads failed. No new measured results.

PEA-004: teacher-output-trained shared codebooks. 54 evaluation rows (3 seeds x 3 block sizes x 2 assignment modes x 3 checkpoints). Same toy task/teacher configuration as v02; no new independent task. Codebook initialized with 16 centers, FP16 codebook rounding in forward pass, teacher logit KL on training examples. Dynamic mode uses dense training-only latent proxy, commitment penalty .05, reassignment every 5 steps; codebook-only mode holds assignment fixed. 100 optimizer steps, LR .008. All non-MLP weights frozen. Evaluate from actual packed NPZ bytes; latent weights discarded at inference. Raw CSV, log and exact executed source retained in experiments/v04. Means at step 100:

block | MLP bytes | initial accuracy | fixed accuracy | dynamic accuracy | dynamic teacher KL | dynamic teacher agreement
4 | 5214 | .5819 | .6660 | .7264 | .3079 | .7854
8 | 4702 | .4264 | .5514 | .6549 | .5477 | .6730
16 | 4830 | .3896 | .5493 | .5882 | .7104 | .6080

Teacher .8160. Block-4 storage reduction 9.43x for MLP only, 108224 / 64286 = 1.68x whole-weight estimate. Dynamic method improved quality at equal stored size, but still fails quality gate. No speed or RAM measurement for compressed runtime. Dense latent proxy incurs training memory, so cannot yet assume it scales to Kimi. Evaluation split reused across v02/v04; treat as development benchmark and reserve fresh holdout before further tuning. v04 source uses fallback path for original local experiment layout; repository layout resolves v02 correctly. Run from repository root via python experiments/v04/distill_codes.py in a unique working directory to avoid overwriting results.csv; or use an absolute script path from the run directory. PEA-003 remains unexecuted.

PEA-005: actual synthetic native-format disk streaming run (not full Kimi). 64 synthetic experts, each three matrices with latent D=3584/H=3072, 2,113,929,216 parameters and 1,123,024,896 bytes on disk. 512 MiB RLIMIT_AS; peak process RSS 99.0078 MiB. 6.15367 s for 64 expert evaluations; 96.151 ms per expert; logical read rate 0.18250 GB/s, likely page-cached; no physical SSD bandwidth claim. Three selected experts checked against alternate row tiling (127 vs 64), max relative L2 2.23205e-7. Both paths share the decoder; this is not an independent verification of official packing. Initial 256 MiB address-space run failed with MemoryError during file generation. No further quantization beyond generated synthetic MXFP4 codes. No actual checkpoint, no router, attention, shared experts, KV cache or end-to-end quality. Source and JSON in experiments/v05. Approximate extrapolation 92*16*96.15 ms = 141.5 s/token routed experts alone, not a measured full-model result. User target needs acceleration and/or genuinely small representation. Official config uses custom routed expert packing; verify layout before parsing. Sources https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json and https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf .

PEA-006: bounded real Kimi byte sampling harness newly authored; no measured result yet. HTTP range request requires strict 206 and exact Content-Range; max range 8 MiB; default 3 shards, up to 18 one-MiB slices. Lossless zlib/xz and reversible nibble/bitplane transforms, compare exact bytes. Not sufficient to demonstrate global entropy, semantic compression or Kimi inference. Only publishes metrics/hash, not weights. GitHub workflow proposed for real-model execution; results pending verification.

## Recovered real-model runs (Actions run 49689494083)
PEA-003 completed. TinyStories-8M revision 8612e3b15c66ffa94eaa6ee0de5c96edd2d630af, 1920 evaluated tokens. Original CSV and corpus SHA-256 preserved. FP32 CE 1.47505, PPL 4.3713. 4-bit MLP CE 1.63320 (PPL 5.1202), agreement .81146, 2,244,048 MLP bytes. 2-bit CE 6.35039 (PPL 572.72), 1,195,472 bytes. Shared dictionary B4 K16 CE 7.29331 (PPL 1470.43), 527,986 bytes. 8-bit CE 1.47424, agreement .98802. All extreme methods fail. Fixed other weights 62,032,896 bytes; target label is model name, not independently verified parameter count. Evaluation is a small sample of validation text, only MLP compression, float reconstruction, no actual compressed runtime. No corpus text redistributed; input hash retained. Original artifact 16948278970. Do not use this validation sample for training.
PEA-006 completed. Exact original ZIP artifact 16949959524 stored in experiments/v06/kimi_byte_screen.zip (Git blob f1d332eb8d536e7e1f30da043f2bb661b847aac8). Kimi revision 80aff651e9b2d2f5b9f70f92a0a7a77054418e16. 18 x 1 MiB slices, 12 BF16 and 6 U8 packed, 108 codec evaluations, all roundtrips verified. Sampled expert matrices come from only expert 0, layer 47, three projections. Mean best codec savings as previously reported ~23.81% BF16, ~5.19% U8. Not a model-wide entropy bound. No original weights redistributed.
PEA-007: new bounded shared-right-subspace diagnostic: three layers (1,47,92), three projections, eight spread expert IDs, six basis-fit / two held-out, 64 sampled rows each, ranks 4–64, shared vs per-expert oracle, Gaussian activation proxy. Actual bytes pinned to v06 revision, strict 206 ranges, 256 MiB cumulative range cap (index download excluded). Known synthetic rank-8 shared subspace recovered at 9.59e-8 relative weight L2; known MXFP4 code/scale fixture verified. Source and selftest exact bytes hash verified. Assumes low-nibble-first and contiguous per-row E8M0 scales; real official layout not independently checked yet. Oracle sees held-out expert weights and is a diagnostic upper bound, not zero-shot prediction. Sampling only 64 rows means ranks above 64 untested; no whole-matrix compression or inference conclusion. Actual run pending.

PEA-007 completed: Actions run 49692151729 artifact 16950971681, archived verbatim at experiments/v07/structure_results.zip (SHA-256 e3921f4aabbd1bbe044493c54cc008ac282d9f5588158824e72d5a9492e43b5d). 9 successful layer/projection cases, 0 errors, 72 expert matrix samples (64 rows per sample), 10,821,968 range bytes, 90 metric rows. Same pinned Kimi revision as v06. Unweighted means across the 9 cases:

rank | shared retained energy | shared output relative L2 | per-expert oracle retained energy
4 | .00126014 | .999399 | .0864322
8 | .00249784 | .998950 | .164297
16 | .00498448 | .998148 | .310341
32 | .00993650 | .995608 | .574600
64 | .01968768 | .991348 | 1.0

Rank-64 shared energy ranges .0178317–.0214590. This is close to isotropic random projection expectations r/d = .01786 to .02083 at d=3584 or 3072. Individual rank64 is exact by construction because just 64 rows were sampled; do not extrapolate to full matrices. No teacher activations; decoder layout assumption still needs official verification. Decision: deprioritize unconditional linear cross-expert sharing. Does not disprove activation-aware sharing or trained nonlinear functions.

PEA-008 proposed: actual pretrained TinyStories-8M MLP function replacement. Three equal-parameter variants: independent narrow core, tied wider core, tied wider core applied recurrently three times. Train on actual teacher intermediate activations, then end-to-end KL, evaluate on fresh validation stories after skipping the first 100 used previously, use exact story hashes and pinned model/dataset revision. FP16 serialization of unique replacement tensors only; fixed teacher tensors counted separately. Recurrence uses more compute, not FLOP-matched. One seed initial screening; not frontier benchmark, full-model compressed runtime, or final quality gate. Harness/workflow authored; results not yet measured.
