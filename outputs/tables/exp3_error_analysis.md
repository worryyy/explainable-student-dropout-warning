# Experiment 3: Held-Out Error Analysis for B1 and C

Held-out test set: N = 885; rows are true classes and columns are predicted classes. Class order is Dropout, Enrolled, Graduate.

## B1 Confusion Matrix

| True Class | Predicted Dropout | Predicted Enrolled | Predicted Graduate | Support |
| --- | --- | --- | --- | --- |
| Dropout | 201 | 44 | 39 | 284 |
| Enrolled | 37 | 75 | 47 | 159 |
| Graduate | 23 | 54 | 365 | 442 |

## C Confusion Matrix

| True Class | Predicted Dropout | Predicted Enrolled | Predicted Graduate | Support |
| --- | --- | --- | --- | --- |
| Dropout | 199 | 54 | 31 | 284 |
| Enrolled | 35 | 84 | 40 | 159 |
| Graduate | 21 | 46 | 375 | 442 |

## Error Summary

| Model | Accuracy | Macro-F1 | Dropout Recall | Enrolled Recall | Graduate Recall | Total Errors | True-Enrolled Errors | Predicted-Enrolled Errors | Enrolled-Involved Errors | Share of Total Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.7243 | 0.6690 | 0.7077 | 0.4717 | 0.8258 | 244 | 84 | 98 | 182 | 0.7459 |
| C | 0.7435 | 0.6909 | 0.7007 | 0.5283 | 0.8484 | 227 | 75 | 100 | 175 | 0.7709 |

"True-Enrolled Errors" are actual Enrolled students predicted as another class; "Predicted-Enrolled Errors" are non-Enrolled students predicted as Enrolled. Enrolled-Involved Errors is their disjoint sum, and its share uses Total Errors as denominator.
