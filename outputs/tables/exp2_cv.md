# Experiment 2: Five-Stage Early-Warning Cross-Validation

Fixed CV-selected configuration: HGB::balanced (model = HGB, class_weight = balanced). Training set only: N = 3,539; each stage is refitted from scratch with the same stratified folds (random_state = 42).

| Stage | Raw Features | Accuracy | Macro-F1 | Dropout Precision | Dropout Recall | Dropout F1 | Enrolled F1 | Graduate F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 18 | 0.5428 ± 0.0091 | 0.4890 ± 0.0127 | 0.5250 ± 0.0128 | 0.5171 ± 0.0146 | 0.5208 ± 0.0084 | 0.2979 ± 0.0357 | 0.6483 ± 0.0108 |
| A1 | 24 | 0.6112 ± 0.0115 | 0.5526 ± 0.0195 | 0.6392 ± 0.0286 | 0.5937 ± 0.0320 | 0.6146 ± 0.0183 | 0.3350 ± 0.0524 | 0.7083 ± 0.0118 |
| B0 | 24 | 0.6965 ± 0.0100 | 0.6307 ± 0.0109 | 0.7281 ± 0.0228 | 0.6763 ± 0.0181 | 0.7011 ± 0.0157 | 0.3920 ± 0.0080 | 0.7989 ± 0.0105 |
| B1 | 30 | 0.7378 ± 0.0088 | 0.6768 ± 0.0097 | 0.7858 ± 0.0096 | 0.7264 ± 0.0462 | 0.7542 ± 0.0272 | 0.4486 ± 0.0279 | 0.8275 ± 0.0074 |
| C | 36 | 0.7728 ± 0.0113 | 0.7203 ± 0.0119 | 0.8252 ± 0.0174 | 0.7493 ± 0.0410 | 0.7847 ± 0.0235 | 0.5240 ± 0.0149 | 0.8522 ± 0.0058 |

Each cell is CV mean ± std. Stage definitions: A0 = ENTRY_STRICT; A1 = A0 + FIN_MACRO; B0 = A0 + SEM1; B1 = A1 + SEM1; C = all 36 raw features.
