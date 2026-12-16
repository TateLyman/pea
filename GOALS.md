# PEA permanent success criteria

## Permanent user mandate (verbatim)

> Kimi, latest model, 2GB ram usage or less, highest reasoning, all capabilities, 1:1, infinite ussage, extradinarly fast, as fast as if the highest kimi plan was being used.)

This is the target, not an achieved result. Read GOALS.md, HANDOFF.md and research/RESULTS.md before continuing. Do not lower the target or claim success without independent end-to-end evidence. Preserve all results and failures.

User reaffirmed 2026-12-15: continue investigating radically different AI architectures if needed; do not lower the intelligence, memory or speed goals.

## Required outcome (not achieved)
- Reference: Kimi K3.1 Pro, pinned official checkpoint and maximum-effort behavior, including stochastic decoding, reasoning, coding, long context, instruction following, tool use and any supported modalities.
- Quality: no demonstrated material degradation on preregistered independent tests; exact teacher output distribution is stronger evidence than benchmark parity. Finite tests cannot prove universal equivalence.
- Memory: at most 2,000,000,000 bytes total peak inference memory for the runtime, including weights, activations, KV cache, draft, caches and auxiliary processes. Report OS and physical memory overhead separately, plus context limits. Target a fully resident checkpoint; external-storage exact inference is a distinct intermediate track and must disclose its complete storage requirement.
- Speed: maximize measured batch-one generation speed and end-to-end latency on explicitly identified commodity hardware. Initial screening target 20 tokens/s (engineering assumption, not user-specified threshold); report prefill, decode, context, p50/p95, cold and warm runs, power and actual physical IO. Do not substitute batch throughput for latency.
- Local use: no provider token caps or paid inference API dependence, disclose hardware/storage/electricity/training costs. No guarantee of perpetual zero cost.
- Reproducibility: release code, pinned inputs, data hashes, raw metrics, negative results, quality gates, and memory/speed measurement method. Update HANDOFF.md every stage.

All architecture choices may change: tokenization, reasoning representation, learned programs, recurrent state, retrieval, model weights, training, kernels and memory scheduling. The target is a research objective, not a guaranteed feasible outcome. Do not present toy success or a compressed subsystem as Kimi equivalence. Stop or revise failed hypotheses, not the evidence standard.
