# Training logs

[Back to the comparison](../../README.md#results-and-findings)

These CSV files contain selected metrics from the original training records. Rates use fractions.
A blank cell means the metric was unavailable or validation did not run at that epoch.

| Run | Coverage |
| --- | --- |
| [E01](e01.csv) | Validation Recall@1 every two epochs through epoch 120, transcribed from checkpoint history. |
| [E02](../metrics.json) | Evaluation only. See the dinov3 object for the frozen CLS baseline. |
| [E03](e03.csv) | All 22 completed epochs before the interruption. |
| [E04a](e04a.csv) | Selected metrics for all 30 epochs. |
| [E04b](e04b.csv) | All 30 epochs. Epochs 26–30 come from the post-resume CSV excerpt. |
| [E04c](e04c.csv) | All 80 epochs. Epoch 68 is the best by Recall@1 and epoch 80 is the final checkpoint. |

TAR at the target FMR of 0.001 is calculated as one minus the corresponding FNMR.
