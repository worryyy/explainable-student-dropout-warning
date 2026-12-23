# Experiment 2: Five-Stage Early-Warning Held-Out Test Results

Fixed configuration: HGB::balanced; held-out test set: N = 885. True Dropout support = 284. TP/FN/FP count actual Dropout students correctly detected, actual Dropout students missed, and non-Dropout students flagged as Dropout.

| Stage | Raw Features | Accuracy | Macro-F1 | Dropout Precision | Dropout Recall | Dropout F1 | Enrolled F1 | Graduate F1 | Dropout TP | Dropout FN | Dropout FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 18 | 0.5379 | 0.4866 | 0.5484 | 0.5387 | 0.5435 | 0.2791 | 0.6373 | 153 | 131 | 126 |
| A1 | 24 | 0.5853 | 0.5339 | 0.6151 | 0.6021 | 0.6085 | 0.3195 | 0.6736 | 171 | 113 | 107 |
| B0 | 24 | 0.6915 | 0.6226 | 0.7248 | 0.6585 | 0.6900 | 0.3704 | 0.8075 | 187 | 97 | 71 |
| B1 | 30 | 0.7243 | 0.6690 | 0.7701 | 0.7077 | 0.7376 | 0.4518 | 0.8175 | 201 | 83 | 60 |
| C | 36 | 0.7435 | 0.6909 | 0.7804 | 0.7007 | 0.7384 | 0.4898 | 0.8446 | 199 | 85 | 56 |

All metrics and counts are read from outputs/metrics.json; the five subsets are locked in feature_subset definitions.
