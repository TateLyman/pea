# Evaluation protocol v1 (proposed, not validated)

## Two distinct targets
A: fully resident tiny checkpoint plus runtime <= 2,000,000,000 bytes peak memory. B: disk-backed inference <= same RAM, with external checkpoint size reported separately. Neither track permits remote teacher calls at inference for the local-unlimited claim. Report CPU, OS, thread count, context, KV cache, speed, watts if measured, storage and memory methodology.

## Quality gate
Preregister teacher checkpoint/revision, prompt templates, sampling parameters, reasoning budget, context lengths, datasets, exact versions and evaluation harness. Initial proposal: paired score degradation <= 1 percentage point on each selected held-out reasoning/coding/instruction task, with an appropriate confidence interval for non-inferiority; no material regression in rare or adversarial cases. Measure teacher agreement, next-token KL, perplexity, pass@1 (with repeated trials and confidence intervals), long-context behavior, tool use, and multi-turn tasks. A task score is not universal intelligence; exact model equivalence would require stronger guarantees. Never use evaluation data for training or hyperparameter selection. Record contamination risks and negative results. Toy results are screening evidence only.

## Compression accounting
2 GB / 2.8T parameters = 0.005714 bits/parameter before runtime, embeddings, shared experts and attention. A new representation needs structure far beyond scalar quantization. All byte estimates must identify whether actual packed files, in-memory representations, or theoretical counts. Include dictionaries, sparse indices, scales, metadata, decoders, external knowledge, and all uncompressed tensors. Compare equal-byte baselines; distinguish peak RSS, cgroup memory and mapped file cache. Track latency independently of memory.

## Methods and ablations
- Strong conventional quantization (4/3/2/1 bit, activation-aware where feasible)
- Shared low-rank expert and layer factors, learned vector dictionaries, residual coding
- Teacher-output-aware discrete code learning, layer sensitivity and rate-distortion optimization
- Iterative/recurrent inference and student distillation (architecture changes, not pure quantization)
- Exact offloading/streaming, caching and prefetching
- Negative controls: independent weights, permuted expert assignments, OOD activations, random seeds.

## Run record
Date, immutable input revisions, command, seed, environment, calibration and evaluation split hashes, code commit, raw output, packed byte size, RAM/speed if measured, outcome, limitations. Do not overwrite raw results; use unique run directories in new experiments.
