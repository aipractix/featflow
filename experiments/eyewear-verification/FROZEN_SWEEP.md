# Frozen DINOv3 · Pooling and resolution

Does the eyewear model benefit from local patch features or a larger input?
Use the [original study setup](README.md) and the same validation split.
The sweep adds no dependencies, downloads the same timm checkpoint if needed
and performs inference only.

```bash
DATA=datasets/glasses/valid
W=runs/glasses_r50/weights/best.pt
bash experiments/eyewear-verification/scripts/dinov3_sweep.sh \
    --data "$DATA" --device 0 --baseline "$W"
```

Omit --baseline and its value to run just the six frozen methods.
For offline use pass --weights /path/to/model.safetensors.
Use --batch 8 if GPU memory is limited. Keep the same batch size for comparisons.
Relative paths resolve from the repository root.

| ID | H × W | Patch count | Representation | Width |
| --- | --- | ---: | --- | ---: |
| E02a | 128 × 256 | 128 | CLS (original E02) | 384 |
| E02b | 128 × 256 | 128 | Mean patch | 384 |
| E02c | 128 × 256 | 128 | CLS + mean patch | 768 |
| E02d | 224 × 448 | 392 | CLS | 384 |
| E02e | 224 × 448 | 392 | Mean patch | 384 |
| E02f | 224 × 448 | 392 | CLS + mean patch | 768 |

Each resolution shares one extraction pass across three pooling methods.
Patch means exclude CLS and register tokens. Each branch is L2-normalized
before concatenation, then the combined vector is normalized again.
This gives equal weight to the two branches in cosine similarity.

The script fixes validation rows, labels and pair sampling across methods.
Compare a/b/c and d/e/f to isolate pooling. Compare a/d, b/e and c/f for
resolution. Upscaling cannot restore lost source detail. Pick the primary
metric in advance and verify the chosen variant on an untouched test set.

## Outputs

The default is runs/eyewear/frozen-YYYYMMDD-HHMMSS. Use --output with a new
or empty directory to override. The script updates the following after each method.

- summary.md contains a table ready for review.
- summary.csv contains raw fractions and milliseconds.
- metrics.json includes the operating points, environment and checkpoint hashes.

Check for six frozen rows and an optional E01 row before reporting.
Latency measures separate batch-one forward calls including frozen pooling,
with three warmups and 20 timed calls. It excludes loading and transfers.
E01 uses the existing baseline timing function. The shared extraction pass
is separate from the latency measurements.

Only --save-embeddings writes NPZ files. Keep these private because they
include relative paths, labels and feature vectors. No training is performed.
