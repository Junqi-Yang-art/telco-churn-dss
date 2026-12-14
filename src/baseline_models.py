# -*- coding: utf-8 -*-
"""
职能A - 对比模型模块
负责：训练 & 评估逻辑回归与 XGBoost，作为 MLP 的 Baseline
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, classification_report, confusion_matrix
)


class BaselineModel:
    """通用的基线模型包装器，内部可替换为 LR / XGBoost 等。"""

    def __init__(self, model, model_name):
        self.model = model
        self.model_name = model_name

    def train(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        # 兜底：若模型只有 decision_function（极少数情况）
        return self.model.decision_function(X)

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def evaluate(self, X_test, y_test):
        proba = self.predict_proba(X_test)
        y_pred = (proba >= 0.5).astype(int)

        metrics = {
            "准确率 Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "AUC": round(roc_auc_score(y_test, proba), 4),
            "精确率 Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "召回率 Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        }

        print("\n" + "-" * 50)
        print(f"【{self.model_name}】测试集评估结果")
        print("-" * 50)
        for k, v in metrics.items():
            print(f"  {k:<15} : {v}")
        print("\n混淆矩阵：")
        print(confusion_matrix(y_test, y_pred))
        print("\n分类报告：")
        print(classification_report(y_test, y_pred, digits=4))

        return metrics


def build_logistic_regression(random_state=42):
    from sklearn.linear_model import LogisticRegression
    return BaselineModel(
        LogisticRegression(max_iter=1000, random_state=random_state, C=1.0),
        model_name="逻辑回归 (Logistic Regression)",
    )


def build_xgboost(random_state=42):
    from xgboost import XGBClassifier
    return BaselineModel(
        XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        model_name="XGBoost",
    )
