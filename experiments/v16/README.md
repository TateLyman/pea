# PEA-016: direct packed MXFP4 matrix-vector kernel

Build and reproduce on an x86-64 Linux CPU supporting AVX2 and FMA:

```sh
g++ -O3 -std=c++17 -mavx2 -mfma -ffp-contract=off kernel.cpp -o kernel
./kernel 3072 3584 15
./kernel 3584 3072 15
./kernel 1024 4096 15
```

Local environment: AMD EPYC 9V74 (virtualized), 5 available CPUs, single-threaded kernel, Linux, 512 MiB RLIMIT_AS. Results are medians of 15 executions per method, with reference computed using double accumulation. Packed matrices are synthetic, cache-resident, using interleaved 16 packed E2M1 bytes and one E8M0 byte per 32 weights. That is NOT a validated serialization of Kimi's official checkpoint. No activation quantization, attention, expert routing, disk reads, full model or generation measured.

AVX2 lookup uses byte shuffle into signed integer codes scaled by 2, float conversion and FMA on FP32 activations. No full FP32 weight matrix. Table baseline precomputes per-input code products; slower here. Arithmetic reordering means small FP error; no bit-identical teacher guarantee. Raw results in results.jsonl, source and results verified by Git blob hashes a505d7822d175590b75dcd1f312706e1d711e030 and 9abdb7ab530a7d3d4677761c6c0e9ac83f7f1d78. Next: official layout/activation verification, actual native checkpoint tensors, fused gate/up/down, cold storage and hard system memory accounting.
