# FeatFlow scripts

Run from the repository root in your active Python environment. All relative
paths resolve from that root. Set PYTHON to select a specific interpreter.
The scripts use the local src directory. Install missing training and export
dependencies with `python -m pip install -e '.[train,onnx]'` in a clean environment.

See the [eyewear study](../experiments/eyewear-verification/README.md) for E01 and E02.

## Generic glasses recipe

Prepare datasets/glasses/{train,valid}/{normal,smart}/ID/image.jpg with
disjoint identities across splits. The default recipe downloads pretrained
weights on first use. Add pretrained=false for random initialization.

```bash
bash scripts/train.sh configs/glasses.yaml --device 0 batch=32
W=runs/glasses_r50/weights/best.pt
bash scripts/evaluate.sh "$W" datasets/glasses/valid
bash scripts/export.sh "$W"
```

Export writes runs/glasses_r50/export/model.onnx and its JSON metadata.
Use --output to choose another file. ONNX Runtime verification is enabled by default.

## Other recipes

The training script forwards its arguments to the corresponding YAML
recipe. Use a separate --output directory for each new run. Put named options
before key=value overrides.

```bash
bash scripts/train.sh configs/face.yaml
bash scripts/train.sh configs/product.yaml
bash scripts/train.sh configs/face_partial_fc.yaml --output runs/partial_trial
```

## Compare two embedding runs

```bash
python examples/demo.py
bash scripts/benchmark.sh demo.npz --batch-size 128
```

Replace demo.npz with aligned reference and candidate matrices and a labels
array. This reports cosine similarity, top-1 agreement and Recall@1.
It does not measure runtime latency or throughput.
