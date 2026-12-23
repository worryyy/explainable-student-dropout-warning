# Experiment 1: Held-Out Test Evaluation of All Eight Configurations

Held-out test set: N = 885. All eight configurations were refitted on the full training partition after the CV winner was locked. Test metrics were never used for selection.

| Model | Weighting | Accuracy | Macro-F1 | Dropout Precision | Dropout Recall | Dropout F1 | Enrolled F1 | Graduate F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR | None | 0.7706 | 0.6969 | 0.7855 | 0.7606 | 0.7728 | 0.4593 | 0.8587 |
| LR | Balanced | 0.7254 | 0.6885 | 0.8178 | 0.6796 | 0.7423 | 0.5025 | 0.8208 |
| DT | None | 0.6746 | 0.6117 | 0.6864 | 0.6937 | 0.6900 | 0.3561 | 0.7889 |
| DT | Balanced | 0.6712 | 0.6066 | 0.7065 | 0.6866 | 0.6964 | 0.3486 | 0.7746 |
| RF | None | 0.7797 | 0.6848 | 0.8014 | 0.7817 | 0.7914 | 0.4017 | 0.8612 |
| RF | Balanced | 0.7605 | 0.7076 | 0.8266 | 0.7218 | 0.7707 | 0.5015 | 0.8505 |
| HGB | None | 0.7537 | 0.6861 | 0.7707 | 0.7218 | 0.7455 | 0.4610 | 0.8519 |
| HGB (selected) | Balanced | 0.7435 | 0.6909 | 0.7804 | 0.7007 | 0.7384 | 0.4898 | 0.8446 |

The row marked (selected) is the CV-locked configuration; every value is read from outputs/metrics.json and displayed with four decimals.
