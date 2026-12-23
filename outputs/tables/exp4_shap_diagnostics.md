# Experiment 4: SHAP Additivity Diagnostics

Additivity check: for every test sample, base_value + sum(grouped_shap) is compared with the model output in the stated space. The maximum absolute error must be below the locked tolerance.

| Model | Samples | Raw Features | Encoded Features | Explainer | SHAP Output Space | Base Value | Max \|Additivity Error\| | Tolerance | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 885 | 30 | 230 | TreeExplainer | decision_function (raw margin) | -0.34227 | 1.599e-14 | 1e-03 | PASS |
| C | 885 | 36 | 236 | TreeExplainer | decision_function (raw margin) | -0.44437 | 6.439e-14 | 1e-03 | PASS |

Per-sample raw SHAP, grouped SHAP, feature mappings and model-space outputs are stored in outputs/artifacts for independent verification.
