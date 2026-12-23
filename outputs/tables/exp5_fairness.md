# Experiment 5: Empirical Subgroup Fairness Audit

Held-out test set: N = 885. B1 is the primary early-warning model; C is the full-information comparator. FPR definition: FP / (FP + TN), where positive means predicted Dropout.

| Model | Dimension | Subgroup | N | True Dropout Rate | Predicted Dropout Rate | Dropout Recall | Dropout Precision | Non-Dropout FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | Gender | 0 | 570 | 0.2439 | 0.2298 | 0.6906 | 0.7328 | 0.0812 |
| B1 | Gender | 1 | 315 | 0.4603 | 0.4127 | 0.7241 | 0.8077 | 0.1471 |
| B1 | Age at enrollment | <= 22 | 596 | 0.2315 | 0.2047 | 0.6159 | 0.6967 | 0.0808 |
| B1 | Age at enrollment | > 22 | 289 | 0.5052 | 0.4810 | 0.7945 | 0.8345 | 0.1608 |
| B1 | Scholarship holder | 0 | 680 | 0.3897 | 0.3574 | 0.7245 | 0.7901 | 0.1229 |
| B1 | Scholarship holder | 1 | 205 | 0.0927 | 0.0878 | 0.4737 | 0.5000 | 0.0484 |
| B1 | Tuition fees up to date | 0 | 109 | 0.8532 | 0.9358 | 0.9677 | 0.8824 | 0.7500 |
| B1 | Tuition fees up to date | 1 | 776 | 0.2461 | 0.2049 | 0.5812 | 0.6981 | 0.0821 |
| C | Gender | 0 | 570 | 0.2439 | 0.2351 | 0.7050 | 0.7313 | 0.0835 |
| C | Gender | 1 | 315 | 0.4603 | 0.3841 | 0.6966 | 0.8347 | 0.1176 |
| C | Age at enrollment | <= 22 | 596 | 0.2315 | 0.1980 | 0.6014 | 0.7034 | 0.0764 |
| C | Age at enrollment | > 22 | 289 | 0.5052 | 0.4740 | 0.7945 | 0.8467 | 0.1469 |
| C | Scholarship holder | 0 | 680 | 0.3897 | 0.3456 | 0.7094 | 0.8000 | 0.1133 |
| C | Scholarship holder | 1 | 205 | 0.0927 | 0.0976 | 0.5789 | 0.5500 | 0.0484 |
| C | Tuition fees up to date | 0 | 109 | 0.8532 | 0.9174 | 0.9570 | 0.8900 | 0.6875 |
| C | Tuition fees up to date | 1 | 776 | 0.2461 | 0.1997 | 0.5759 | 0.7097 | 0.0769 |

## Between-Group Gaps

Gap definition: max(subgroup metric) - min(subgroup metric) across the two subgroups.

| Model | Dimension | Dropout Recall Gap | FPR Gap |
| --- | --- | --- | --- |
| B1 | Gender | 0.0335 | 0.0659 |
| B1 | Age at enrollment | 0.1786 | 0.0801 |
| B1 | Scholarship holder | 0.2508 | 0.0745 |
| B1 | Tuition fees up to date | 0.3866 | 0.6679 |
| C | Gender | 0.0085 | 0.0341 |
| C | Age at enrollment | 0.1931 | 0.0704 |
| C | Scholarship holder | 0.1305 | 0.0649 |
| C | Tuition fees up to date | 0.3811 | 0.6106 |

All subgroup metrics are empirical test-set estimates, not causal effects.
