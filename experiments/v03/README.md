# PEA-003 — real pretrained checkpoint screening (not yet run)
Install requirements in a clean environment. Provide an independently held-out UTF-8 text file, and run from root:
```sh
python experiments/v03/pretrained.py --text heldout.txt --out v03.csv
```
Pin model revision and record corpus hash. For initial screening use TinyStories validation text; also use unrelated text for OOD. The model and corpus are not bundled. This is a first-pass harness only and has not been executed here because network access to Hugging Face failed. It reconstructs float32 weights for quality measurement, not compressed inference. It does not benchmark speed or memory, and may use considerable memory storing teacher logits. Limit tokens as needed. Add activation-aware code learning and distillation after the baseline is established. Do not use this as a Kimi benchmark.
