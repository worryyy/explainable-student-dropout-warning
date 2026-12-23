# Experiment 4: Top 15 Raw Features by Grouped Dropout-Class Mean |SHAP|

All held-out test samples are explained: N = 885 per model; no subsampling. For each sample and each raw feature, signed SHAP values of all one-hot encoded columns are summed first: grouped_shap[i, raw_feature] = sum_j shap_dropout[i, encoded_j]. Importance is then mean_i(abs(grouped_shap[i, raw_feature])) across all 885 test samples. Absolute values are never taken before the within-sample sum.

Spearman correlation between raw feature values and signed grouped Dropout SHAP values is a directional reference only and is not a causal effect.

| Rank | Model | Raw Feature | Stage Group | Encoding | Mean \|SHAP\| | Spearman rho (Directional, Not Causal) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | B1 | Curricular units 1st sem (approved) | SEM1 | NUMERIC | 0.98453 | -0.9350 |
| 2 | B1 | Tuition fees up to date | FIN_MACRO | BINARY | 0.50757 | -0.5692 |
| 3 | B1 | Age at enrollment | ENTRY_STRICT | NUMERIC | 0.25543 | 0.6113 |
| 4 | B1 | Curricular units 1st sem (enrolled) | SEM1 | NUMERIC | 0.19664 | 0.7903 |
| 5 | B1 | Curricular units 1st sem (grade) | SEM1 | NUMERIC | 0.18945 | -0.4689 |
| 6 | B1 | Course | ENTRY_STRICT | NOMINAL | 0.17557 | Not applicable (nominal) |
| 7 | B1 | Admission grade | ENTRY_STRICT | NUMERIC | 0.17438 | 0.2460 |
| 8 | B1 | Unemployment rate | FIN_MACRO | NUMERIC | 0.15890 | 0.9356 |
| 9 | B1 | Gender | ENTRY_STRICT | BINARY | 0.13847 | 0.8208 |
| 10 | B1 | Curricular units 1st sem (evaluations) | SEM1 | NUMERIC | 0.12192 | -0.4960 |
| 11 | B1 | Previous qualification (grade) | ENTRY_STRICT | NUMERIC | 0.11595 | -0.1124 |
| 12 | B1 | GDP | FIN_MACRO | NUMERIC | 0.10660 | -0.0698 |
| 13 | B1 | Displaced | ENTRY_STRICT | BINARY | 0.10594 | 0.8375 |
| 14 | B1 | Curricular units 1st sem (credited) | SEM1 | NUMERIC | 0.09104 | 0.5724 |
| 15 | B1 | Debtor | FIN_MACRO | BINARY | 0.08902 | 0.5697 |
| 1 | C | Curricular units 2nd sem (approved) | SEM2 | NUMERIC | 1.04342 | -0.9666 |
| 2 | C | Tuition fees up to date | FIN_MACRO | BINARY | 0.49918 | -0.5692 |
| 3 | C | Curricular units 1st sem (approved) | SEM1 | NUMERIC | 0.30012 | -0.8285 |
| 4 | C | Age at enrollment | ENTRY_STRICT | NUMERIC | 0.24932 | 0.6891 |
| 5 | C | Unemployment rate | FIN_MACRO | NUMERIC | 0.20128 | 0.9202 |
| 6 | C | Admission grade | ENTRY_STRICT | NUMERIC | 0.19708 | 0.5125 |
| 7 | C | Course | ENTRY_STRICT | NOMINAL | 0.17759 | Not applicable (nominal) |
| 8 | C | Previous qualification (grade) | ENTRY_STRICT | NUMERIC | 0.15397 | -0.4086 |
| 9 | C | Curricular units 2nd sem (evaluations) | SEM2 | NUMERIC | 0.14261 | 0.2671 |
| 10 | C | Curricular units 1st sem (grade) | SEM1 | NUMERIC | 0.13110 | 0.0975 |
| 11 | C | GDP | FIN_MACRO | NUMERIC | 0.12430 | 0.0388 |
| 12 | C | Curricular units 2nd sem (enrolled) | SEM2 | NUMERIC | 0.10658 | 0.8664 |
| 13 | C | Curricular units 2nd sem (grade) | SEM2 | NUMERIC | 0.10373 | -0.5497 |
| 14 | C | Father's occupation | ENTRY_STRICT | NOMINAL | 0.09686 | Not applicable (nominal) |
| 15 | C | Debtor | FIN_MACRO | BINARY | 0.09222 | 0.5414 |

Mean |SHAP| is displayed with five decimals. Spearman rho is computed only for numeric/binary raw features between the raw feature value and the signed grouped Dropout SHAP value; it is a directional reference, not causation.
