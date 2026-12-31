# Experiments

| Study | Available methods | Evidence |
| --- | --- | --- |
| [Eyewear verification](eyewear-verification/README.md) | ResNet50, frozen DINOv3, projection and full fine-tuning | [80.88% Recall@1 · 2,500 IDs](eyewear-verification/README.md#results-and-findings) |
| Fashion visual retrieval | Planned | Pending |
| Text-to-image retrieval | Planned | Pending |

## Add a study

1. Copy [TEMPLATE.md](TEMPLATE.md) to a task directory as README.md. Use a stable task name.
2. Assign method IDs within that study. Keep an ID stable across reruns. Record overrides and the seed for every run.
3. Put study recipes in configs/ and executable commands in scripts/ within that directory. Keep reusable implementations in src/featflow.
4. Run from the repository root. Use a fresh runs/ subdirectory for each run. Record the commit, software versions, device, dataset revision and split.
5. Review the evidence before publishing aggregates in results/. Keep image paths, identity labels, embeddings, private weights and raw data local.

A study asks a question. A method describes a way to answer it. A run is one execution with a fixed dataset, configuration and seed.
