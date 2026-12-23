# Experiment 3: Binary Sensitivity Analysis

Task: Dropout=1 vs Non-Dropout=0; positive class = Dropout, negative class = Non-Dropout. The same 8:2 split and fixed CV-selected configuration (HGB, class_weight = balanced) are used for B1 and C only; no further tuning or model search is performed.

| Stage | Positives (Dropout) | Negatives (Non-Dropout) | Dropout Precision | Dropout Recall | Dropout F1 | ROC-AUC | PR-AUC (Average Precision) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 284 | 601 | 0.7357 | 0.7254 | 0.7305 | 0.8880 | 0.8432 |
| C | 284 | 601 | 0.7852 | 0.7852 | 0.7852 | 0.9084 | 0.8741 |

ROC-AUC uses sklearn.metrics.roc_auc_score; PR-AUC uses sklearn.metrics.average_precision_score (average precision).
