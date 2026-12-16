# End-to-end acceptance contract (PEA-025)
The verbatim user mission in GOALS.md supersedes this engineering protocol. No claim of achievement yet.

## Reference
Pin latest official Kimi model, revision, tokenizer, chat template, modalities, max context, reasoning mode, sampling temperature/top-p, and serving implementation. Recheck latest at final acceptance. Record actual highest-plan latency with the same prompts/context/output length and region/time windows; the 20 tok/s engineering screen is not sufficient to establish parity with the highest plan.

## Quality
- Exact checkpoint route: compare actual native reference tokenization, all modalities, router/attention states, per-token logits and sampling distributions, cache rollback, generated outputs and tool calls. Finite checks do not constitute universal proof; if claiming exactness, provide a mathematical equivalence argument for operations and numerical semantics plus implementation tests.
- Alternative architecture route: preregister held-out evaluation suite and margins before training or seeing results. Include broad reasoning, novel coding tasks with executable tests, instruction adherence, multilingual, factual knowledge, tool use, vision if supported, long-context retrieval/recall and robustness. Use independent task instances; report failures, paired confidence intervals and subgroup performance. Passing a finite suite establishes only measured noninferiority, not universal 1:1.
- Provisional screening: no >1 percentage point degradation on any chosen task with adequate statistical power, and report KL/CE, rare failures, tool success and token count. This is an engineering filter, not user permission to degrade quality or substitute benchmark parity for full equivalence.
- No reference teacher, API, remote computation, answer cache populated from test set, or hidden external dependencies during local student inference. Distinguish a disk-backed exact runtime from a genuinely resident compressed model. Disclose all storage, preprocessing, training, inference dependencies and capability differences.

## Memory and speed
Define 2 GB as 2,000,000,000 bytes. Test with a hard memory cap (e.g. isolated Linux cgroup v2 memory.max and memory.swap.max=0), measure memory.peak including charged file cache, all child processes, tokenizer, sampler, KV, draft, workspace; report GPU/accelerator allocations separately and count them in combined budget. Measure OS footprint separately. A hard cgroup cap can exclude unrelated host allocations; disclose limitations. Test clean standalone process, not trainer/evaluator; log all failures and out-of-memory cases. Test cold/warm starts and contexts up to official supported maximum without silently shortening it.
Record hardware, CPU/GPU, storage, measured bandwidth, thread counts, power, tokenization, time to first token, batch-one decode tok/s, end-to-end time, p50/p95 and generated token lengths. Compare same prompt workload to measured reference service and original native model where feasible. No use of batch throughput to claim single-user latency. Unlimited means no provider inference caps or per-token API billing, not infinite free power or hardware life.

## Progress gates
1. Synthetic/unit correctness.
2. Real checkpoint tensor and operation validation against independent reference.
3. Small whole-model end-to-end quality and standalone capped memory/speed.
4. Actual Kimi full model or alternative student trained with sufficiently representative reference data, all capabilities evaluated.
5. Independent reproduction, no material unexplained discrepancy. No finite empirical test can remove all doubt; record remaining uncertainty and never claim proof beyond evidence.
Any missed gate remains open. All results, raw measurements, source revision and assumptions stay in RESULTS.md/HANDOFF.md/IDEAS.md.
