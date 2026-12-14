# -*- coding: utf-8 -*-
"""
职能A - 数据预处理模块
负责：数据加载、清洗、编码、标准化、SMOTE 不平衡处理
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE


class DataPreprocessor:
    """电信客户流失数据预处理类"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.label_encoders = {}
        self.scaler = None
        self.state_columns = []
        self.feature_columns_ = None
        self._fitted = False

    def _load_csv(self, path):
        """读取 CSV 文件，自动兼容逗号分隔"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到文件：{path}")
        return pd.read_csv(path)

    def _clean(self, df):
        """数据清洗：缺失值、异常值"""
        df = df.copy()
        # 1) 记录缺失情况（如无缺失则跳过）
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            print(f"[预处理] 发现 {missing_count} 个缺失值，采用均值/众数填充。")
            for col in df.columns:
                if df[col].dtype in [np.float64, np.int64]:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])
        else:
            print("[预处理] 数据集无缺失值，跳过填充。")

        # 2) 去除明显的异常负值（费用/分钟数不能为负）
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in ["Area code", "Account length"]]
        for col in numeric_cols:
            n_neg = (df[col] < 0).sum()
            if n_neg > 0:
                print(f"[预处理] 特征 {col} 有 {n_neg} 个负值，已裁剪为 0。")
                df[col] = df[col].clip(lower=0)

        return df

    def _encode(self, df, is_train=True):
        """类别特征编码：
        - 二值 (Yes/No, True/False) -> 0/1
        - State 独热编码
        - Area code 标签编码
        """
        df = df.copy()

        # 二值特征
        binary_map = {"Yes": 1, "No": 0, True: 1, False: 1, "True": 1, "False": 0}
        for col in ["International plan", "Voice mail plan"]:
            if col in df.columns:
                df[col] = df[col].map(binary_map).fillna(0).astype(int)

        if "Churn" in df.columns:
            df["Churn"] = df["Churn"].map({True: 1, False: 0, "True": 1, "False": 0}).astype(int)

        # Area code 标签编码
        if "Area code" in df.columns:
            if is_train or "area_code" not in self.label_encoders:
                le = LabelEncoder()
                df["Area code"] = le.fit_transform(df["Area code"].astype(str))
                self.label_encoders["area_code"] = le
            else:
                le = self.label_encoders["area_code"]
                # 处理未知类别 -> 映射到最常见的类别
                df["Area code"] = df["Area code"].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else 0
                )

        # State 独热编码
        if "State" in df.columns:
            if is_train or not self.state_columns:
                dummies = pd.get_dummies(df["State"], prefix="State", drop_first=False)
                self.state_columns = list(dummies.columns)
                df = pd.concat([df.drop(columns=["State"]), dummies], axis=1)
            else:
                dummies = pd.get_dummies(df["State"], prefix="State", drop_first=False)
                # 对齐到训练集的列
                for col in self.state_columns:
                    if col not in dummies.columns:
                        dummies[col] = 0
                dummies = dummies[self.state_columns]
                df = pd.concat([df.drop(columns=["State"]), dummies], axis=1)

        return df

    def _standardize(self, X, is_train=True):
        """连续特征 Z-score 标准化"""
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        # 排除二值特征（值仅为 0/1 的列），不对其做标准化
        cols_to_scale = [c for c in numeric_cols if X[c].nunique() > 2]

        if is_train or self.scaler is None:
            self.scaler = StandardScaler()
            X[cols_to_scale] = self.scaler.fit_transform(X[cols_to_scale])
        else:
            X[cols_to_scale] = self.scaler.transform(X[cols_to_scale])
        return X

    def fit_transform_train(self, train_path):
        """训练集：完整流程 -> 返回 (X, y)"""
        print("\n" + "=" * 60)
        print("【职能A】训练集预处理开始")
        print("=" * 60)

        df = self._load_csv(train_path)
        print(f"[1/4] 原始训练集规模：{df.shape[0]} 行 × {df.shape[1]} 列")

        df = self._clean(df)
        print(f"[2/4] 数据清洗完成。")

        df = self._encode(df, is_train=True)
        print(f"[3/4] 类别编码完成，特征维度：{df.shape[1] - 1}")

        y = df["Churn"].values
        X = df.drop(columns=["Churn"])
        self.feature_columns_ = list(X.columns)

        X = self._standardize(X, is_train=True)
        print(f"[4/4] Z-score 标准化完成。")

        # SMOTE 不平衡处理
        pos_ratio = np.mean(y) * 100
        print(f"\n[SMOTE] 原始流失客户比例：{pos_ratio:.2f}% ({int(y.sum())}/{len(y)})")
        smote = SMOTE(random_state=self.random_state)
        X_res, y_res = smote.fit_resample(X, y)
        print(f"[SMOTE] 处理后规模：{len(y_res)} 条，正负样本比约 1:1")

        self._fitted = True
        print("【职能A】训练集预处理完成 ✓")
        return X_res, y_res, X, y  # 返回 SMOTE 后数据 + 原始标准化数据（用于评估）

    def transform_test(self, test_path):
        """测试集：使用训练集的同一套规则进行转换"""
        if not self._fitted:
            raise RuntimeError("请先对训练集执行 fit_transform_train 后再处理测试集。")

        print("\n" + "=" * 60)
        print("【职能A】测试集预处理（复用训练集规则）")
        print("=" * 60)

        df_raw = self._load_csv(test_path)
        print(f"原始测试集规模：{df_raw.shape[0]} 行")

        df = self._clean(df_raw)
        df = self._encode(df, is_train=False)

        # 对齐特征列顺序
        if "Churn" in df.columns:
            y = df["Churn"].values
            X = df.drop(columns=["Churn"])
        else:
            y = None
            X = df

        # 补全缺失列 / 过滤多余列
        for col in self.feature_columns_:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_columns_]

        X = self._standardize(X, is_train=False)
        print("测试集预处理完成 ✓")

        return X, y, df_raw

    def save(self, path):
        """保存预处理器（供后续推理/队友使用）"""
        with open(path, "wb") as f:
            pickle.dump({
                "label_encoders": self.label_encoders,
                "scaler": self.scaler,
                "state_columns": self.state_columns,
                "feature_columns_": self.feature_columns_,
                "random_state": self.random_state,
            }, f)
        print(f"[保存] 预处理器已写入：{path}")
