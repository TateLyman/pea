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
