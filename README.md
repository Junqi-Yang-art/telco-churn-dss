# 电信客户流失预警与挽留决策支持系统

基于机器学习与深度学习的电信客户流失预测项目：从原始客户数据出发，完成数据预处理、类别不平衡处理、多模型训练与对比、指标评估与可视化，并导出可供业务决策使用的客户流失风险清单。

## 主要特性

- **端到端流水线**：一键完成「数据读取 → 预处理 → 训练 → 评估 → 可视化 → 结果导出」
- **类别不平衡处理**：对训练集使用 SMOTE 过采样，缓解流失客户占比过低的问题
- **多模型对比**：MLP 神经网络（TensorFlow/Keras）与逻辑回归、XGBoost 两类基线模型同台评估
- **完整评估体系**：Accuracy / AUC / Precision / Recall / F1-score，并输出 ROC 曲线、混淆矩阵、概率分布、特征重要性、风险漏斗等图表
- **业务可用输出**：导出 TOP 高风险客户清单，含流失概率、风险等级与中文描述，可直接用于挽留策略制定

## 项目结构

```
.
├── data/                          # 数据集（按 8:2 预先划分）
│   ├── churn-bigml-80.csv         # 训练集（2666 条）
│   └── churn-bigml-20.csv         # 测试集（667 条）
├── docs/images/                   # README 展示用图表
├── src/                           # 核心模块
│   ├── data_preprocessing.py      # 清洗 / 编码 / 标准化 / SMOTE
│   ├── mlp_model.py               # MLP 神经网络训练与评估
│   ├── baseline_models.py         # 逻辑回归、XGBoost 基线模型
│   ├── export_results.py          # 预测结果导出与高风险客户预览
│   ├── visualization.py           # 基础评估图表
│   └── visualization_advanced.py  # 高级分析图表
├── run_churn_prediction.py        # 主程序入口（一键运行）
├── requirements.txt
└── output/                        # 运行产物（已 git 忽略）
```

## 数据集

采用 BigML 公开的电信客户流失数据集（Telco Customer Churn）：

| 项目 | 说明 |
| --- | --- |
| 样本量 | 3333 条客户记录 |
| 特征 | 20 个，覆盖账户信息、套餐类型、日/晚/夜间/国际通话时长与费用、客服呼叫次数等 |
| 标签 | `Churn`（是否流失） |
| 流失占比 | 483 / 3333 ≈ 14.49%（类别不平衡） |
| 划分 | 训练集 2666 条（80%）/ 测试集 667 条（20%） |

## 环境要求

- Python 3.9+
- 依赖见 `requirements.txt`（pandas、scikit-learn、imbalanced-learn、TensorFlow、XGBoost、matplotlib、seaborn、openpyxl）

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
python run_churn_prediction.py
```

可选参数：

```bash
python run_churn_prediction.py --train path/to/train.csv --test path/to/test.csv \
                               --epochs 100 --batch-size 32 --seed 42
```

## 输出说明

运行结束后，`output/` 目录下会生成：

| 文件 | 内容 |
| --- | --- |
| `model_comparison_<timestamp>.csv` | 三模型指标对比表 |
| `testset_predictions_<timestamp>.csv / .xlsx` | 测试集逐样本流失概率与风险分级 |
| `mlp_model_<timestamp>.keras` | 训练好的 MLP 模型 |
| `preprocessor_<timestamp>.pkl` | 预处理管道（编码器 + 标准化器），供推理复用 |
| `mlp_training_curve_<timestamp>.png` | 训练/验证损失与准确率曲线 |
| `figures/` | ROC 曲线、混淆矩阵、概率分布、特征重要性、风险漏斗、雷达图等图表 |

## 实验结果

测试集（667 条）上的指标对比：

| 模型 | Accuracy | AUC | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- | --- |
| 逻辑回归 | 0.8621 | 0.8083 | 0.5211 | 0.3895 | 0.4458 |
| XGBoost | 0.9550 | 0.9099 | 0.8571 | 0.8211 | 0.8387 |
| MLP 神经网络 | 0.9175 | 0.9102 | 0.7564 | 0.6211 | 0.6821 |

> 单次随机划分下的结果，未做交叉验证，具体数值会随随机种子与训练轮次波动。MLP 的 AUC 略高于 XGBoost，但后者的精确率、召回率与 F1 更优，实际选型需结合挽留成本与召回要求权衡。

## 图表预览

| 训练曲线 | 模型对比 |
| --- | --- |
| ![训练曲线](docs/images/fig1_training_curves.png) | ![模型对比](docs/images/fig2_model_comparison.png) |

| ROC 曲线 | 风险分布 |
| --- | --- |
| ![ROC](docs/images/fig4_roc_curves.png) | ![风险分布](docs/images/fig5_risk_distribution.png) |

![特征重要性](docs/images/fig6_feature_importance.png)

## 说明

- 仓库仅包含项目源码、数据集与展示图表；课程论文等本地材料不在版本控制范围内（见 `.gitignore`）。
- 数据集版权归原始发布方所有，本项目仅用于学习与研究。

## 许可证

本项目基于 [MIT License](LICENSE) 开源，可自由使用、修改与商用，仅需保留原始版权声明。
