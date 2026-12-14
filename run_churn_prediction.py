# -*- coding: utf-8 -*-
"""
职能A - 主程序入口（一键运行版）
===================================
流程：
  1. 读取 80% 训练集 / 20% 测试集
  2. 数据预处理（清洗、编码、标准化、SMOTE）
  3. 训练 MLP 神经网络 + 训练 逻辑回归/XGBoost 基线模型
  4. 测试集评估，输出对比表格
  5. 导出测试集预测结果（给职能B 的大模型分析使用）

使用方法：
    python run_churn_prediction.py
    # 或指定自定义数据路径：
    python run_churn_prediction.py --train path/to/train.csv --test path/to/test.csv
"""
import os
import sys
import warnings
import argparse
import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 保证在任何目录下运行都能找到 src
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.data_preprocessing import DataPreprocessor
from src.mlp_model import MLPChurnModel
from src.baseline_models import build_logistic_regression, build_xgboost
from src.export_results import export_predictions_to_csv, preview_high_risk
from src.visualization import generate_all_figures
from src.visualization_advanced import generate_all_advanced_figures

# 默认路径（相对于项目根目录）
DEFAULT_TRAIN = os.path.join(HERE, "data", "churn-bigml-80.csv")
DEFAULT_TEST = os.path.join(HERE, "data", "churn-bigml-20.csv")
OUTPUT_DIR = os.path.join(HERE, "output")


def parse_args():
    parser = argparse.ArgumentParser(description="职能A - 客户流失预测主程序")
    parser.add_argument("--train", default=DEFAULT_TRAIN, help="训练集 CSV 路径")
    parser.add_argument("--test", default=DEFAULT_TEST, help="测试集 CSV 路径")
    parser.add_argument("--epochs", type=int, default=100, help="MLP 训练轮次")
    parser.add_argument("--batch-size", type=int, default=32, help="MLP batch size")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "#" * 60)
    print("# 电信客户流失预警与挽留决策支持系统")
    print("#          职能A：数据预处理 + MLP 神经网络预测")
    print("#" * 60)

    # =================== 1. 数据预处理 ===================
    preprocessor = DataPreprocessor(random_state=args.seed)
    X_train_smote, y_train_smote, X_train_raw, y_train_raw = \
        preprocessor.fit_transform_train(args.train)
    X_test, y_test, df_test_raw = preprocessor.transform_test(args.test)

    # 保存预处理器（方便后续推理用）
    preprocessor.save(os.path.join(OUTPUT_DIR, f"preprocessor_{timestamp}.pkl"))

    # =================== 2. 训练 & 评估 MLP ===================
    print("\n" + "=" * 60)
    print("【步骤 1/3】训练 MLP 神经网络")
    print("=" * 60)

    mlp = MLPChurnModel(input_dim=X_train_smote.shape[1], random_state=args.seed)
    mlp.build()
    mlp.model.summary(print_fn=lambda s: print("  " + s))

    # 用原始测试集做验证（SMOTE 后不适合做验证集）
    mlp.train(
        X_train_smote, y_train_smote,
        X_val=X_test, y_val=y_test,
        epochs=args.epochs, batch_size=args.batch_size,
    )

    mlp_metrics = mlp.evaluate(X_test, y_test, model_name="MLP 神经网络")
    mlp.plot_training(os.path.join(OUTPUT_DIR, f"mlp_training_curve_{timestamp}.png"))
    mlp.save(os.path.join(OUTPUT_DIR, f"mlp_model_{timestamp}.keras"))

    mlp_proba = mlp.predict_proba(X_test)

    # =================== 3. 训练 & 评估基线模型 ===================
    print("\n" + "=" * 60)
    print("【步骤 2/3】训练基线模型（逻辑回归 & XGBoost）")
    print("=" * 60)

    lr = build_logistic_regression(random_state=args.seed)
    lr.train(X_train_smote, y_train_smote)
    lr_metrics = lr.evaluate(X_test, y_test)

    xgb = build_xgboost(random_state=args.seed)
    xgb.train(X_train_smote, y_train_smote)
    xgb_metrics = xgb.evaluate(X_test, y_test)

    # =================== 4. 对比表格 ===================
    print("\n" + "=" * 60)
    print("【步骤 3/3】模型性能对比汇总")
    print("=" * 60)

    comparison = pd.DataFrame({
        "逻辑回归": lr_metrics,
        "XGBoost": xgb_metrics,
        "MLP 神经网络": mlp_metrics,
    })
    print("\n", comparison)

    comparison.to_csv(
        os.path.join(OUTPUT_DIR, f"model_comparison_{timestamp}.csv"),
        encoding="utf-8-sig",
    )
    print(f"\n[保存] 对比表已写入：model_comparison_{timestamp}.csv")

    # =================== 5. 导出预测结果 ===================
    print("\n" + "=" * 60)
    print("【输出】预测结果导出（给职能B 使用）")
    print("=" * 60)

    output_csv = os.path.join(OUTPUT_DIR, f"testset_predictions_{timestamp}.csv")
    output_xlsx = os.path.join(OUTPUT_DIR, f"testset_predictions_{timestamp}.xlsx")

    df_out = export_predictions_to_csv(df_test_raw, mlp_proba, output_csv, true_labels=y_test)
    export_predictions_to_csv(df_test_raw, mlp_proba, output_xlsx, true_labels=y_test)

    # TOP-5 高风险客户预览
    preview_high_risk(df_out, top_n=5)

    # =================== 6. 生成论文图表 ===================
    print("\n" + "=" * 60)
    print("【图表】生成论文可视化图表")
    print("=" * 60)

    lr_proba = lr.predict_proba(X_test)
    xgb_proba = xgb.predict_proba(X_test)

    generate_all_figures(
        mlp_history=mlp.history,
        mlp_model=mlp,
        lr_model=lr,
        xgb_model=xgb,
        X_test=X_test,
        y_test=y_test,
        df_predictions=df_out,
        feature_names=preprocessor.feature_columns_,
        mlp_proba=mlp_proba,
        lr_proba=lr_proba,
        xgb_proba=xgb_proba,
    )

    # =================== 7. 高级可视化图表 ===================
    metrics_all = {
        "MLP Neural Network": mlp_metrics,
        "XGBoost": xgb_metrics,
        "Logistic Regression": lr_metrics,
    }
    generate_all_advanced_figures(
        X_test=X_test, y_test=y_test,
        df_raw_features=df_test_raw,
        mlp_proba=mlp_proba, lr_proba=lr_proba, xgb_proba=xgb_proba,
        mlp_model=mlp, lr_model=lr, xgb_model=xgb,
        df_predictions=df_out,
        feature_names=preprocessor.feature_columns_,
        input_dim=X_test.shape[1],
        metrics_dict=metrics_all,
    )

    print("\n" + "=" * 60)
    print("🎉 职能A 全流程执行完毕！")
    print(f"📁 输出目录：{OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
