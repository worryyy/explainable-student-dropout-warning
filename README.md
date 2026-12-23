# 学生退学风险早期预警：实验复现代码

本目录是独立、可复现的实验代码包，包含原始数据、实验 1–5 的核心实现、固定版本的结果产物，以及只读的独立验收脚本。

## 目录结构

```text
experiment_code_submission/
├── README.md
├── requirements.txt
├── data/
│   └── data.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_prep.py
│   ├── experiments.py
│   ├── plotting.py
│   └── run_all.py
├── verification/
│   └── verify_outputs.py
└── outputs/
    ├── env_info.json
    ├── metrics.json
    ├── artifacts/
    │   ├── exp2_test_predictions.npz
    │   ├── exp3_binary_predictions.npz
    │   ├── shap_b1.npz
    │   └── shap_c.npz
    ├── figures/
    │   ├── fig1_target_dist.png
    │   ├── fig2_early_warning.png
    │   ├── fig3_confusion_matrices.png
    │   ├── fig4_shap_b1.png
    │   ├── fig5_shap_c.png
    │   └── fig6_fairness_audit.png
    └── tables/
        ├── exp1_cv.md
        ├── exp1_test.md
        ├── exp2_cv.md
        ├── exp2_test.md
        ├── exp3_binary_sensitivity.md
        ├── exp3_error_analysis.md
        ├── exp4_shap_diagnostics.md
        ├── exp4_shap_top15.md
        ├── exp5_fairness.md
        ├── feature_dictionary.md
        └── target_distribution.md
```

## 环境与安装

- 解释器：CPython 3.12.14。
- 直接依赖：numpy、pandas、scikit-learn、shap、matplotlib、scipy，以及独立验收脚本读取 PNG 元数据所需的 Pillow；版本见 `requirements.txt`。
- 以下命令均在 `experiment_code_submission/` 根目录执行。

```bash
python --version
pip install -r requirements.txt
```

## 直接验收已有结果

使用随包提供的固定结果产物做独立、只读验收，不重新训练模型：

```bash
python verification/verify_outputs.py
```

预期共有 23 组 `PASS`，最后一行是 `ALL CHECKS PASSED: 23/23 acceptance groups`。验收覆盖实验 1–5 的指标、交叉验证记录、混淆矩阵、SHAP 分组与加性校验、分群体公平性、统计表、图片及环境版本。

## 从零重跑实验 1–5 并验收

先删除已有 `outputs/`，再由总入口重新读取 `data/data.csv`，依次运行实验 1–5，并生成指标文件、审计数组、统计表和 6 张图片，最后运行独立验收：

### Windows PowerShell

```powershell
Remove-Item .\outputs -Recurse -Force; python .\src\run_all.py; if ($LASTEXITCODE -eq 0) { python .\verification\verify_outputs.py }
```

### Windows CMD

```bat
rmdir /s /q outputs && python src\run_all.py && python verification\verify_outputs.py
```

### Bash（macOS / Linux）

```bash
rm -rf outputs && python src/run_all.py && python verification/verify_outputs.py
```

重跑是确定性的，固定随机种子为 42；超参数、特征分组与预处理均在代码中固定。重跑需要重新拟合全部配置和五个特征阶段，耗时取决于机器性能；成功结束时最后一行验收回执应为 `ALL CHECKS PASSED: 23/23 acceptance groups`。

## 路径与数据约定

- `src/config.py` 中的 `DATA_PATH` 指向 `data/data.csv`，`OUTPUTS_DIR` 指向 `outputs/`；请从提交目录根目录启动命令。
- `verification/verify_outputs.py` 只读取 `outputs/`，不导入 `src/`，也不读取原始数据。
- 原始数据的 SHA-256 为 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`。
- 重跑脚本在结束时校验原始数据哈希前后不变。请保留 `data/data.csv` 原样，不要用表格软件回写保存。
