# -*- coding: utf-8 -*-
"""
职能A - 论文图表可视化模块
生成 publication-ready 高质量图表，供课程论文/答辩PPT使用。
所有图片默认输出至 output/figures/ 目录。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# 设置中文字体和论文风格
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "figures")


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# 1. 训练过程曲线（Loss & AUC）
# =============================================================================
def plot_training_curves(history, save_path=None):
    """
    绘制 MLP 训练过程的 Loss 曲线和 AUC 曲线。
    适合直接插入论文的「模型训练过程」小节。

    参数
    ----
    history : keras.callbacks.History
        model.fit() 返回的 history 对象
    save_path : str, optional
        自定义保存路径
    """
    _ensure_output()
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # --- Loss 曲线 ---
    axes[0].plot(epochs, h["loss"], "b-o", markersize=3, linewidth=1.5, label="训练集 Loss")
    if "val_loss" in h:
        axes[0].plot(epochs, h["val_loss"], "r-s", markersize=3, linewidth=1.5, label="验证集 Loss")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Binary Crossentropy", fontsize=11)
    axes[0].set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # --- AUC 曲线 ---
    axes[1].plot(epochs, h["auc"], "b-o", markersize=3, linewidth=1.5, label="训练集 AUC")
    if "val_auc" in h:
        axes[1].plot(epochs, h["val_auc"], "r-s", markersize=3, linewidth=1.5, label="验证集 AUC")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("AUC", fontsize=11)
    axes[1].set_title("Training & Validation AUC", fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("MLP Model Training Curves", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, "fig1_training_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig1_training_curves.png 已保存 → {path}")
    return path


# =============================================================================
# 2. 三模型性能对比柱状图
# =============================================================================
def plot_model_comparison_bar(comparison_dict, save_path=None):
    """
    绘制逻辑回归 / XGBoost / MLP 三模型的五项指标对比柱状图。

    参数
    ----
    comparison_dict : dict
        形如 {"模型名": {"指标名": 数值, ...}, ...}
    """
    _ensure_output()
    df = pd.DataFrame(comparison_dict).T
    df = df[["准确率 Accuracy", "AUC", "精确率 Precision", "召回率 Recall", "F1-score"]]
    df.columns = ["Accuracy", "AUC", "Precision", "Recall", "F1-score"]

    models = list(df.index)
    metrics = list(df.columns)
    x = np.arange(len(metrics))
    bar_width = 0.25

    colors = ["#4C78A8", "#F58518", "#E45756"]
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, (model, color) in enumerate(zip(models, colors)):
        offset = (i - 1) * bar_width
        bars = ax.bar(x + offset, df.loc[model].values, bar_width,
                      label=model, color=color, edgecolor="white", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8, rotation=45)

    ax.set_xlabel("Evaluation Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig2_model_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig2_model_comparison.png 已保存 → {path}")
    return path


# =============================================================================
# 3. 混淆矩阵热力图
# =============================================================================
def plot_confusion_matrix(y_true, y_pred, labels=None, title="Confusion Matrix",
                          save_path=None):
    """
    绘制单个模型的混淆矩阵热力图。
    labels: ["Not Churn", "Churn"]
    """
    _ensure_output()
    labels = labels or ["Not Churn", "Churn"]
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 16}, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig3_confusion_matrix.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig3_confusion_matrix.png 已保存 → {path}")
    return path


def plot_multi_confusion_matrices(results_dict, save_path=None):
    """
    把多个模型的混淆矩阵横向排列在一张图里。
    results_dict: {"模型名": (y_true, y_pred), ...}
    """
    _ensure_output()
    n = len(results_dict)
    labels = ["Not Churn", "Churn"]
    fig, axes = plt.subplots(1, n, figsize=(n * 5.5, 5), sharey=False)

    for ax, (name, (y_true, y_pred)) in zip(axes, results_dict.items()):
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels,
                    annot_kws={"size": 15}, ax=ax, cbar=False)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True" if ax == axes[0] else "", fontsize=10)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig3_multi_confusion.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig3_multi_confusion.png 已保存 → {path}")
    return path


# =============================================================================
# 4. ROC 曲线对比
# =============================================================================
def plot_roc_curves(models_dict, save_path=None):
    """
    绘制多个模型的 ROC 曲线在同一张图中。
    models_dict: {"模型名": (y_true, y_proba), ...}
    """
    _ensure_output()
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#4C78A8", "#F58518", "#E45756", "#72B7B2"]

    for (name, (y_true, y_proba)), color in zip(models_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("ROC Curves Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig4_roc_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig4_roc_curves.png 已保存 → {path}")
    return path


# =============================================================================
# 5. 客户风险分布图（饼图 + 柱状图）
# =============================================================================
def plot_risk_distribution(df_predictions, save_path=None):
    """
    绘制风险等级分布：饼图 + 柱状图 横向排列。
    df_predictions 需包含 risk_level 列。
    """
    _ensure_output()
    counts = df_predictions["risk_level"].value_counts()
    order = ["高风险", "中风险", "低风险"]
    counts = counts.reindex(order).dropna()

    colors_pie = ["#E45756", "#F58518", "#4C78A8"]
    colors_bar = colors_pie

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # 饼图
    wedges, texts, autotexts = axes[0].pie(
        counts, labels=counts.index, autopct="%1.1f%%",
        colors=colors_pie, startangle=90, explode=[0.05, 0.02, 0],
        textprops={"fontsize": 11})
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
    axes[0].set_title("Risk Level Distribution (Pie)", fontsize=12, fontweight="bold")

    # 柱状图
    bars = axes[1].bar(counts.index, counts.values, color=colors_bar,
                        edgecolor="white", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 3,
                     f"{int(h)}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Risk Level", fontsize=11)
    axes[1].set_ylabel("Number of Customers", fontsize=11)
    axes[1].set_title("Risk Level Distribution (Bar)", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig5_risk_distribution.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig5_risk_distribution.png 已保存 → {path}")
    return path


# =============================================================================
# 6. XGBoost 特征重要性图（Top-15）
# =============================================================================
def plot_feature_importance(xgb_model, feature_names, top_n=15, save_path=None):
    """
    绘制 XGBoost 模型的特征重要性 Top-N 图。
    """
    _ensure_output()
    importances = xgb_model.model.feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.45)))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(imp_df)))
    ax.barh(imp_df["feature"], imp_df["importance"], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Feature Importance (XGBoost Gain)", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importance (XGBoost)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "fig6_feature_importance.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[图表] fig6_feature_importance.png 已保存 → {path}")
    return path


# =============================================================================
# 7. 综合一键生成所有图表（主入口）
# =============================================================================
def generate_all_figures(mlp_history, mlp_model, lr_model, xgb_model,
                        X_test, y_test, df_predictions, feature_names,
                        mlp_proba, lr_proba, xgb_proba,
                        output_dir=None):
    """
    生成论文所需全部图表并保存至 output/figures/。
    """
    global OUTPUT_DIR
    if output_dir:
        OUTPUT_DIR = output_dir
    _ensure_output()

    print("\n" + "=" * 50)
    print("📊 开始生成论文图表...")
    print("=" * 50)

    paths = {}

    # 1. 训练曲线
    paths["training_curves"] = plot_training_curves(mlp_history)

    # 2. 模型对比柱状图
    comparison_dict = {
        "Logistic Regression": lr_model.model.get_params(),
        "XGBoost": xgb_model.model.get_params(),
        "MLP Neural Network": {},
    }
    # 用 metrics 字典重建对比
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
    metrics_map = {}
    for name, proba in [("Logistic Regression", lr_proba),
                         ("XGBoost", xgb_proba),
                         ("MLP Neural Network", mlp_proba)]:
        y_pred = (proba >= 0.5).astype(int)
        metrics_map[name] = {
            "准确率 Accuracy": accuracy_score(y_test, y_pred),
            "AUC": roc_auc_score(y_test, proba),
            "精确率 Precision": precision_score(y_test, y_pred, zero_division=0),
            "召回率 Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
        }
    paths["model_comparison"] = plot_model_comparison_bar(metrics_map)

    # 3. 多模型混淆矩阵
    paths["confusion_matrix"] = plot_multi_confusion_matrices({
        "Logistic Regression": (y_test, lr_model.predict(X_test)),
        "XGBoost": (y_test, xgb_model.predict(X_test)),
        "MLP Neural Network": (y_test, mlp_model.predict(X_test)),
    })

    # 4. ROC 曲线
    paths["roc_curves"] = plot_roc_curves({
        "Logistic Regression": (y_test, lr_proba),
        "XGBoost": (y_test, xgb_proba),
        "MLP Neural Network": (y_test, mlp_proba),
    })

    # 5. 风险分布
    paths["risk_distribution"] = plot_risk_distribution(df_predictions)

    # 6. XGBoost 特征重要性
    paths["feature_importance"] = plot_feature_importance(xgb_model, feature_names, top_n=15)

    print("\n" + "=" * 50)
    print(f"✅ 全部图表已生成 → {OUTPUT_DIR}")
    for k, v in paths.items():
        print(f"   {k}: {v}")
    print("=" * 50)
    return paths
