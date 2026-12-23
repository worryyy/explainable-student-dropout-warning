# Experiment 1: Five-Fold Stratified Cross-Validation

Training set only: N = 3,539; folds = 5; random_state = 42; standard deviation uses ddof = 0 (population std).

Selection rule: Highest 5-fold CV Macro-F1 mean; ties successively by higher CV Dropout F1 mean and CV Accuracy mean; any residual tie is broken by the preregistered configuration order (LR, DT, RF, HGB; within model: unweighted, balanced). The test set is never part of selection.

| Model | Weighting | Accuracy | Macro-F1 | Dropout Precision | Dropout Recall | Dropout F1 | Enrolled F1 | Graduate F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR | None | 0.7759 ± 0.0107 | 0.7008 ± 0.0154 | 0.8095 ± 0.0087 | 0.7739 ± 0.0441 | 0.7907 ± 0.0245 | 0.4552 ± 0.0297 | 0.8566 ± 0.0082 |
| LR | Balanced | 0.7567 ± 0.0105 | 0.7147 ± 0.0081 | 0.8275 ± 0.0100 | 0.7388 ± 0.0474 | 0.7799 ± 0.0284 | 0.5240 ± 0.0196 | 0.8402 ± 0.0152 |
| DT | None | 0.6999 ± 0.0112 | 0.6396 ± 0.0172 | 0.7074 ± 0.0169 | 0.7247 ± 0.0393 | 0.7152 ± 0.0180 | 0.4111 ± 0.0383 | 0.7924 ± 0.0077 |
| DT | Balanced | 0.6866 ± 0.0090 | 0.6266 ± 0.0137 | 0.7174 ± 0.0262 | 0.7071 ± 0.0283 | 0.7118 ± 0.0196 | 0.3845 ± 0.0334 | 0.7834 ± 0.0102 |
| RF | None | 0.7768 ± 0.0091 | 0.6799 ± 0.0110 | 0.8128 ± 0.0153 | 0.7836 ± 0.0281 | 0.7978 ± 0.0210 | 0.3867 ± 0.0287 | 0.8553 ± 0.0082 |
| RF | Balanced | 0.7722 ± 0.0089 | 0.7163 ± 0.0128 | 0.8284 ± 0.0146 | 0.7432 ± 0.0390 | 0.7830 ± 0.0246 | 0.5108 ± 0.0272 | 0.8552 ± 0.0086 |
| HGB | None | 0.7835 ± 0.0159 | 0.7201 ± 0.0163 | 0.8193 ± 0.0153 | 0.7713 ± 0.0402 | 0.7939 ± 0.0210 | 0.5053 ± 0.0202 | 0.8611 ± 0.0132 |
| HGB (selected) | Balanced | 0.7728 ± 0.0113 | 0.7203 ± 0.0119 | 0.8252 ± 0.0174 | 0.7493 ± 0.0410 | 0.7847 ± 0.0235 | 0.5240 ± 0.0149 | 0.8522 ± 0.0058 |

Each cell is CV mean ± std. The row marked (selected) is the unique configuration chosen from these CV values before any test evaluation.
