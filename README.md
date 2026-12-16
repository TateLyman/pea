# PEA — Parameter-Efficient Architecture

## Permanent user mandate (verbatim)

> Kimi, latest model, 2GB ram usage or less, highest reasoning, all capabilities, 1:1, infinite ussage, extradinarly fast, as fast as if the highest kimi plan was being used.)

This is the target, not an achieved result. Read GOALS.md, HANDOFF.md and research/RESULTS.md before continuing. Do not lower the target or claim success without independent end-to-end evidence. Preserve all results and failures.

**Research objective, not an achieved result:** preserve Kimi K3.1 Pro-level reasoning and coding while targeting a self-contained 2 GB peak-RAM runtime on commodity hardware, no per-token API fee. Separately measure checkpoint size, storage, context, speed and electricity. A disk-backed exact model is a different track from a genuinely tiny checkpoint.

Teacher: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). At 2.8T parameters, 2 GB decimal is approximately 0.005714 bits per parameter; conventional quantization alone is not a credible route to a resident checkpoint at this budget. We will experimentally investigate structured compression, learned codes, activation-aware allocation, distillation, recurrence and external storage without asserting equivalence prematurely.

Start with `HANDOFF.md` and `RESEARCH_PROTOCOL.md`. Every measured experiment should include runnable source, raw results, seed/configuration, baseline, failure cases, artifact sizes, and evidence scope. Never report toy accuracy as Kimi quality. No trained Kimi checkpoint exists here yet.
