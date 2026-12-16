# PEA — Parameter-Efficient Architecture

**Research objective, not an achieved result:** preserve Kimi K3.1 Pro-level reasoning and coding while targeting a self-contained 2 GB peak-RAM runtime on commodity hardware, no per-token API fee. Separately measure checkpoint size, storage, context, speed and electricity. A disk-backed exact model is a different track from a genuinely tiny checkpoint.

Teacher: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). At 2.8T parameters, 2 GB decimal is approximately 0.005714 bits per parameter; conventional quantization alone is not a credible route to a resident checkpoint at this budget. We will experimentally investigate structured compression, learned codes, activation-aware allocation, distillation, recurrence and external storage without asserting equivalence prematurely.

Start with `HANDOFF.md` and `RESEARCH_PROTOCOL.md`. Every measured experiment should include runnable source, raw results, seed/configuration, baseline, failure cases, artifact sizes, and evidence scope. Never report toy accuracy as Kimi quality. No trained Kimi checkpoint exists here yet.
