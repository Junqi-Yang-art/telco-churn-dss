# -*- coding: utf-8 -*-
"""
职能A - MLP 多层感知器神经网络预测模块
负责：构建、训练、评估 MLP 模型，并输出流失概率与风险等级
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, classification_report,
    confusion_matrix
)


class MLPChurnModel:
    """MLP 客户流失预测模型（基于 TensorFlow/Keras）"""

    def __init__(self, input_dim, random_state=42):
        self.input_dim = input_dim
        self.random_state = random_state
        self.model = None
        self.history = None
        self._set_seed()

    def _set_seed(self):
        """固定随机种子以保证可复现"""
        import random
        import tensorflow as tf
        os.environ["PYTHONHASHSEED"] = str(self.random_state)
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        tf.random.set_seed(self.random_state)

    def build(self):
        """搭建增强版 MLP（4层 + BatchNorm + L2正则 + 更大容量）"""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.regularizers import l2

        model = Sequential([
            # 输入层 -> 隐藏层1：128节点 + BatchNorm（加速收敛）
            Dense(128, activation="relu",
                  kernel_regularizer=l2(0.0005),
                  input_shape=(self.input_dim,)),
            BatchNormalization(),
            Dropout(0.3),

            # 隐藏层2：64节点
            Dense(64, activation="relu",
                  kernel_regularizer=l2(0.0005)),
            BatchNormalization(),
            Dropout(0.25),

            # 隐藏层3：32节点
            Dense(32, activation="relu",
                  kernel_regularizer=l2(0.0005)),
            Dropout(0.2),

            # 隐藏层4：16节点
            Dense(16, activation="relu",
                  kernel_regularizer=l2(0.0005)),
            Dropout(0.15),

            # 输出层
            Dense(1, activation="sigmoid"),
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        self.model = model
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=200, batch_size=64):
        import tensorflow as tf

        if self.model is None:
            self.build()

        # 早停：验证集 AUC 10 轮不涨就停
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_auc" if X_val is not None else "auc",
            patience=15,
            restore_best_weights=True,
            mode="max",
            verbose=0,
        )

        # 学习率调度：验证集 loss 5 轮不降则降低学习率
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=0,
        )

        if X_val is not None:
            validation_data = (X_val, y_val)
        else:
            validation_data = None

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1,
        )
        return self.history

    def predict_proba(self, X):
        """输出 0~1 的流失概率"""
        proba = self.model.predict(X, verbose=0).flatten()
        return proba

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    @staticmethod
    def risk_level(prob):
        if prob >= 0.7:
            return "高风险"
        elif prob >= 0.4:
            return "中风险"
        else:
            return "低风险"

    def evaluate(self, X_test, y_test, model_name="MLP神经网络"):
        """输出全套评估指标（acc / AUC / precision / recall / f1）"""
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
        print(f"【{model_name}】测试集评估结果")
        print("-" * 50)
        for k, v in metrics.items():
            print(f"  {k:<15} : {v}")
        print("\n混淆矩阵：")
        print(confusion_matrix(y_test, y_pred))
        print("\n分类报告：")
        print(classification_report(y_test, y_pred, digits=4))

        return metrics

    def plot_training(self, save_path):
        """绘制 loss 与 AUC 曲线"""
        if self.history is None:
            print("未训练，无法绘制学习曲线。")
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        history = self.history.history

        axes[0].plot(history["loss"], label="train loss")
        if "val_loss" in history:
            axes[0].plot(history["val_loss"], label="val loss")
        axes[0].set_title("Loss Curve")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Binary Crossentropy")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(history["auc"], label="train AUC")
        if "val_auc" in history:
            axes[1].plot(history["val_auc"], label="val AUC")
        axes[1].set_title("AUC Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("AUC")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[绘图] 学习曲线已保存：{save_path}")

    def save(self, path):
        """保存 Keras 模型"""
        self.model.save(path)
        print(f"[保存] MLP 模型已写入：{path}")

    @classmethod
    def load(cls, path, input_dim):
        import tensorflow as tf
        instance = cls(input_dim=input_dim)
        instance.model = tf.keras.models.load_model(path)
        return instance
