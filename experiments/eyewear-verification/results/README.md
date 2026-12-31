# Reading an eyewear run

[E04c validation history](e04c_validation.csv) · [E01/E02 paired validation metrics](metrics.json) · [Findings and limitations](../README.md#results-and-findings)

E04c CSV values are fractions before percentage formatting. TAR is one minus FNMR at the indicated FMR target. The CSV contains all 40 validation epochs.

In the original E01/E02 JSON, the baseline key identifies E01 and dinov3 identifies E02. The hash fields match the two study YAML files. The evaluation used an existing E01 checkpoint. The training history and dataset revision were not recorded in this report.

In the selected runs/ directory, metrics.json contains the image and identity counts,
seed, configuration hashes, software versions, device and per-model scores.
The git_commit field can be null outside a Git checkout. Record local changes separately.

- recall@1 and recall@5 measure the fraction of eligible queries with a match in the first one or five results.
- eer_approx estimates the error where false match and false non-match rates meet.
- tar@0.001 is the true accept rate at the selected threshold. Check fmr@0.001 for the actual observed rate.
- forward_ms_batch1_median measures 20 batch-one forward calls after three warmups, excluding preprocessing and transfer.

embeddings.npz includes relative filenames, labels and vectors. Keep it private.
The two vector widths differ. Compare per-model metrics, not cross-model cosine scores.

## Publish a reviewed result

Use one row per method in the study README. Link a reviewed aggregate report here.
Record the split revision and counts, commit, config hashes, checkpoint hashes,
seed, exact command with private paths redacted, device and dependency versions.
Verify both models evaluated the same rows. Exclude smoke tests, raw vectors,
private file paths and individual predictions.
