# -*- coding: utf-8 -*-
"""
职能A - 高级可视化模块 (Advanced Visualization)
====================================================
提供论文级「创新 & 高级感」图表，包含：

  1.  radar_chart()             →  多模型多维度雷达图（比柱状图更立体）
  2.  violin_prob_distribution()→  流失概率小提琴+箱线分布图
  3.  correlation_heatmap()     →  特征相关性热力图（带层次聚类）
  4.  funnel_churn_plot()       →  客户流失漏斗图
  5.  calibration_curve()       →  模型概率校准曲线
  6.  mlp_architecture()        →  MLP 网络架构图（科技风节点+连线）
  7.  probability_hist_kde()    →  流失/未流失客户的概率分布堆叠密度图
  8.  pca_scatter_2d()          →  PCA 降维 2D 散点图（带置信椭圆）
  9.  composite_dashboard()     →  综合仪表盘（6 个子图聚合）
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import cm
import seaborn as sns
from math import pi

# ========== 样式与字体 ==========
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# 自定义色板（论文友好、高对比、低饱和）
PALETTE_PAPER = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#EECA3B"]
CMAP_TECH = LinearSegmentedColormap.from_list(
    "tech", ["#e6f4ff", "#9ec5e8", "#4C78A8", "#2c5282"], N=256)
CMAP_DIVERGE = LinearSegmentedColormap.from_list(
    "diverge", ["#E45756", "#ffffff", "#4C78A8"], N=256)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "figures")


def _ensure():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# 1. 雷达图 —— 模型多维度综合比较
# =============================================================================
def radar_chart(metrics_dict, save_path=None):
    """
    三模型 5 项指标雷达图（极坐标下的多边形面积图），
    比柱状图更适合展示「模型综合能力」。

    metrics_dict: {"模型名": {"Accuracy": x, "AUC": x, "Precision": x, "Recall": x, "F1": x}}
    """
    _ensure()
    categories = ["Accuracy", "AUC", "Precision", "Recall", "F1-score"]
    # 统一 key 映射
    def _row(model_dict):
        mapping = {
            "准确率 Accuracy": "Accuracy",
            "AUC": "AUC",
            "精确率 Precision": "Precision",
            "召回率 Recall": "Recall",
            "F1-score": "F1-score",
        }
        return [model_dict.get(c, model_dict.get({
            "Accuracy": "准确率 Accuracy",
            "AUC": "AUC", "Precision": "精确率 Precision",
            "Recall": "召回率 Recall", "F1-score": "F1-score"
        }[c], 0.0)) for c in categories]

    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.5, 8), subplot_kw=dict(polar=True))

    # 背景网格样式
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], categories, fontsize=12, fontweight="bold")
    ax.set_rlabel_position(0)
    plt.yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
               ["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"],
               color="gray", size=9)
    plt.ylim(0.45, 1.02)

    # 填色多边形
    for i, (model, m_dict) in enumerate(metrics_dict.items()):
        values = _row(m_dict) + _row(m_dict)[:1]
        color = PALETTE_PAPER[i]
        ax.plot(angles, values, color=color, linewidth=2.2,
                linestyle="solid", label=model, marker="o", markersize=7)
        ax.fill(angles, values, color=color, alpha=0.18)

    plt.legend(loc="upper right", bbox_to_anchor=(1.15, 1.15), fontsize=11,
               frameon=True, fancybox=True, shadow=True)
    plt.title("Model Multi-Dimensional Comparison\n(Radar Chart)",
              fontsize=14, fontweight="bold", y=1.08)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA1_radar_chart.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] 雷达图 → {path}")
    return path


# =============================================================================
# 2. 小提琴图 + 箱线图 —— 流失概率分布对比
# =============================================================================
def violin_prob_distribution(df_predictions, y_true, save_path=None):
    """
    流失客户 vs 未流失客户 的概率分布小提琴图（内嵌箱线），
    能清楚看出模型区分度。
    """
    _ensure()
    data = pd.DataFrame({
        "Churn Probability": df_predictions["churn_probability"].values,
        "True Label": ["Churn (True)" if y == 1 else "Not Churn (False)"
                       for y in y_true],
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    # --- 小提琴图 ---
    sns.violinplot(x="True Label", y="Churn Probability", data=data,
                   palette=["#4C78A8", "#E45756"], inner="quartile",
                   linewidth=1.2, ax=axes[0])
    sns.stripplot(x="True Label", y="Churn Probability", data=data,
                  size=2, color="black", alpha=0.15, ax=axes[0])
    axes[0].set_title("Churn Probability Distribution\n(Violin + Quartile)",
                      fontsize=13, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Predicted Churn Probability", fontsize=11)
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.6,
                    label="Decision Threshold = 0.5")
    axes[0].legend(loc="upper right")

    # --- 箱线图 ---
    sns.boxplot(x="True Label", y="Churn Probability", data=data,
                palette=["#4C78A8", "#E45756"], width=0.4,
                flierprops={"marker": "o", "markersize": 3}, ax=axes[1])
    axes[1].set_title("Churn Probability Box Plot",
                      fontsize=13, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.6)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA2_violin_prob.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] 小提琴+箱线图 → {path}")
    return path


# =============================================================================
# 3. 特征相关性热力图（带层次聚类 dendrogram）
# =============================================================================
def correlation_heatmap(df_raw_features, top_n=20, save_path=None):
    """
    输入原始数值型特征，输出：
      - 上半部分：层次聚类树状图
      - 下半部分：相关系数矩阵热力图
    top_n: 仅取方差最大的 N 个特征做展示
    """
    _ensure()
    df_num = df_raw_features.select_dtypes(include=[np.number])
    if df_num.shape[1] < 2:
        print("[高级图] 数值特征不足，跳过相关性热力图")
        return None

    # 按方差选 top_n
    variances = df_num.var().sort_values(ascending=False)
    selected = variances.head(min(top_n, len(variances))).index
    df_sel = df_num[selected]

    # 清洗 inf
    df_sel = df_sel.replace([np.inf, -np.inf], np.nan).fillna(0)
    corr = df_sel.corr()

    # 使用 seaborn clustermap（自动带 dendrogram）
    g = sns.clustermap(corr, method="average", cmap=CMAP_DIVERGE,
                       center=0, annot=False, fmt=".2f",
                       figsize=(11, 10),
                       cbar_pos=(0.02, 0.8, 0.05, 0.18),
                       tree_kws={"linewidths": 1.2},
                       linewidths=0.3, linecolor="#dddddd")
    g.ax_heatmap.set_title(f"Feature Correlation Clustermap\n(Top {len(selected)} Features by Variance)",
                           fontsize=13, fontweight="bold", y=1.03)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(),
                                  fontsize=8, rotation=45, ha="right")
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=8)

    path = save_path or os.path.join(OUTPUT_DIR, "figA3_correlation_clustermap.png")
    g.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close("all")
    print(f"[高级图] 特征相关性聚类热力图 → {path}")
    return path


# =============================================================================
# 4. 漏斗图 —— 客户流失漏斗
# =============================================================================
def funnel_churn_plot(y_true, y_proba, risk_threshold_high=0.7,
                       risk_threshold_low=0.4, save_path=None):
    """
    漏斗图：总客户数 → 高风险客户数 → 预测流失数 → 真实流失数
    用于展示「模型筛出的高风险客户与真实流失的关系」
    """
    _ensure()
    total = len(y_true)
    high_risk = int((y_proba >= risk_threshold_high).sum())
    predicted_churn = int((y_proba >= 0.5).sum())
    actual_churn = int(y_true.sum())

    stages = ["Total Customers", "High-Risk (p>=0.7)",
              "Predicted Churn (p>=0.5)", "Actual Churn"]
    values = [total, high_risk, predicted_churn, actual_churn]
    colors = ["#2c5282", "#4C78A8", "#F58518", "#E45756"]

    fig, ax = plt.subplots(figsize=(9, 6.5))

    max_val = values[0]
    height = 0.8 / len(stages)
    for i, (stage, val, color) in enumerate(zip(stages, values, colors)):
        width = 0.9 * (val / max_val)
        x_center = 0.5
        rect = FancyBboxPatch((x_center - width/2, 0.95 - i*0.22 - height),
                              width, height,
                              linewidth=1.5, edgecolor="#333333",
                              facecolor=color, alpha=0.85,
                              boxstyle="round,pad=0.01,rounding_size=0.02",
                              mutation_aspect=2.2)
        ax.add_patch(rect)

        # 数值标注
        pct = val / total * 100
        ax.text(x_center, 0.95 - i*0.22 - height/2,
                f"{stage}\n{val:,} customers  ({pct:.1f}%)",
                ha="center", va="center", color="white",
                fontsize=11, fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Customer Churn Funnel",
                 fontsize=14, fontweight="bold", y=0.98)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA4_funnel_churn.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] 流失漏斗图 → {path}")
    return path


# =============================================================================
# 5. 校准曲线 (Reliability Diagram)
# =============================================================================
def calibration_curve(y_true, probas_dict, n_bins=10, save_path=None):
    """
    对比多模型的概率校准曲线。
    probas_dict: {"模型名": proba_array}
    """
    _ensure()
    from sklearn.calibration import calibration_curve

    fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    for i, (name, proba) in enumerate(probas_dict.items()):
        try:
            frac_pos, mean_pred = calibration_curve(y_true, proba,
                                                     n_bins=n_bins, strategy="uniform")
            color = PALETTE_PAPER[i % len(PALETTE_PAPER)]
            axes[0].plot(mean_pred, frac_pos, "o-", color=color,
                         linewidth=1.8, markersize=5, label=name, alpha=0.9)

            # 右边：概率分布直方图
            axes[1].hist(proba, bins=n_bins, alpha=0.35,
                         color=color, label=name, edgecolor="white",
                         linewidth=0.5, density=True)
        except Exception as e:
            print(f"[警告] {name} 校准曲线失败: {e}")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfectly Calibrated")
    axes[0].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[0].set_ylabel("Fraction of Positives", fontsize=11)
    axes[0].set_title("Calibration Curve (Reliability Diagram)",
                      fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10, loc="lower right")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Predicted Probability", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].set_title("Probability Distribution",
                      fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA5_calibration_curve.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] 校准曲线图 → {path}")
    return path


# =============================================================================
# 6. MLP 架构图（科技感节点+连线）
# =============================================================================
def mlp_architecture(input_dim=65, layers=(64, 32, 1), save_path=None):
    """
    手工绘制 MLP 架构图：输入层 → 隐藏层1 → 隐藏层2 → 输出层
    圆形节点 + 连线，配合科技蓝配色。
    """
    _ensure()
    fig, ax = plt.subplots(figsize=(13, 7))

    # 布局参数
    x_positions = [0.08, 0.32, 0.58, 0.85]
    layer_sizes = [min(input_dim, 20), layers[0], layers[1], layers[2]]
    # 输入层用 min(input_dim, 20) 绘制示意节点数（太多看不清）
    actual_layers = [input_dim, layers[0], layers[1], layers[2]]

    layer_names = [
        f"Input Layer\n({actual_layers[0]} features)",
        f"Hidden Layer 1\n({layers[0]} neurons, ReLU + Dropout 0.3)",
        f"Hidden Layer 2\n({layers[1]} neurons, ReLU + Dropout 0.2)",
        f"Output Layer\n({layers[2]} neuron, Sigmoid)"
    ]

    # 颜色
    layer_colors = ["#9ec5e8", "#4C78A8", "#F58518", "#E45756"]

    # 计算每个节点坐标
    node_positions = []
    for l, size in enumerate(layer_sizes):
        y_positions = np.linspace(0.15, 0.85, size) if size > 1 else [0.5]
        node_positions.append([(x_positions[l], y) for y in y_positions])

    # 绘制连线（稀疏采样以免太乱）
    for l in range(len(node_positions) - 1):
        layer_a = node_positions[l]
        layer_b = node_positions[l + 1]
        # 输入层节点太多，只采样前 15 个连线
        if l == 0:
            layer_a_draw = layer_a[:min(15, len(layer_a))]
        else:
            layer_a_draw = layer_a

        for (x1, y1) in layer_a_draw:
            for (x2, y2) in layer_b:
                ax.plot([x1, x2], [y1, y2], color="#a0b4c9",
                        linewidth=0.3, alpha=0.35)

    # 绘制节点
    for l, nodes in enumerate(node_positions):
        color = layer_colors[l]
        for (x, y) in nodes:
            circle = Circle((x, y), 0.013, facecolor=color,
                           edgecolor="#2c5282", linewidth=1.0, alpha=0.92,
                           zorder=10)
            ax.add_patch(circle)

    # 层级标签
    for l, name in enumerate(layer_names):
        x = x_positions[l]
        ax.text(x, 0.06, name, ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#2c5282",
                bbox=dict(boxstyle="round,pad=0.4",
                         facecolor="#f0f6fc", edgecolor="#9ec5e8",
                         linewidth=1.2))

    # 输入层节点多时画省略号
    if layer_sizes[0] > 20:
        ax.text(x_positions[0], 0.88, "...", fontsize=14, fontweight="bold",
                ha="center", color="#2c5282")
        ax.text(x_positions[0], 0.12, "...", fontsize=14, fontweight="bold",
                ha="center", color="#2c5282")

    # 箭头标注数据流方向
    for l in range(len(x_positions) - 1):
        mid_x = (x_positions[l] + x_positions[l + 1]) / 2
        ax.annotate("", xy=(x_positions[l + 1] - 0.03, 0.95),
                    xytext=(x_positions[l] + 0.03, 0.95),
                    arrowprops=dict(arrowstyle="->", color="#2c5282",
                                    lw=1.8, alpha=0.7))
        ax.text(mid_x, 0.97, "Data Flow →", ha="center",
                fontsize=10, color="#2c5282", style="italic")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.05)
    ax.axis("off")
    ax.set_title("MLP Neural Network Architecture",
                 fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA6_mlp_architecture.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] MLP 架构图 → {path}")
    return path


# =============================================================================
# 7. 概率密度分布对比（堆叠 KDE）
# =============================================================================
def probability_hist_kde(y_true, y_proba, save_path=None):
    """
    流失客户 vs 未流失客户的预测概率分布 KDE 图，
    展示模型对两类客户的区分度。
    """
    _ensure()
    proba_churn = y_proba[y_true == 1]
    proba_no_churn = y_proba[y_true == 0]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # 填充 KDE 曲线
    sns.kdeplot(data=proba_no_churn, fill=True, color="#4C78A8",
                alpha=0.45, linewidth=2, label="Not Churn", ax=ax)
    sns.kdeplot(data=proba_churn, fill=True, color="#E45756",
                alpha=0.45, linewidth=2, label="Churn", ax=ax)

    # 阈值竖线
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5, alpha=0.7,
               label="Decision Threshold (0.5)")

    # 填充重叠区域阴影
    ax.axvspan(0.4, 0.7, alpha=0.08, color="gray",
               label="Ambiguous Zone")

    ax.set_xlabel("Predicted Churn Probability", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Predicted Probability Density by True Label\n(Kernel Density Estimate)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper center")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA7_probability_kde.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] 概率密度对比图 → {path}")
    return path


# =============================================================================
# 8. PCA 降维散点图（2D）
# =============================================================================
def pca_scatter_2d(X, y, save_path=None):
    """
    PCA 降维到 2D 后的散点图，流失/未流失客户用不同颜色，
    并画 95% 置信椭圆。
    """
    _ensure()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    df_2d = pd.DataFrame({
        "PC1": X_2d[:, 0],
        "PC2": X_2d[:, 1],
        "Label": ["Churn" if yi == 1 else "Not Churn" for yi in y],
    })

    fig, ax = plt.subplots(figsize=(9, 7))

    colors = {"Not Churn": "#4C78A8", "Churn": "#E45756"}
    for label, group in df_2d.groupby("Label"):
        ax.scatter(group["PC1"], group["PC2"], c=colors[label],
                   alpha=0.55, s=25, edgecolor="white", linewidth=0.4,
                   label=f"{label} (n={len(group)})")

        # 置信椭圆
        mean_x, mean_y = group["PC1"].mean(), group["PC2"].mean()
        cov = np.cov(group["PC1"], group["PC2"])
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = eigvals.argsort()[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        angle = np.degrees(np.arctan2(*eigvecs[:, 0][::-1]))
        width, height = 2 * np.sqrt(eigvals) * 2.45  # 95% CI
        from matplotlib.patches import Ellipse
        ellip = Ellipse(xy=(mean_x, mean_y), width=width, height=height,
                        angle=angle, edgecolor=colors[label],
                        fc="None", lw=1.8, ls="--", alpha=0.7)
        ax.add_patch(ellip)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
                  fontsize=11)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
                  fontsize=11)
    ax.set_title("2D PCA Projection of Customer Feature Space",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    path = save_path or os.path.join(OUTPUT_DIR, "figA8_pca_scatter.png")
    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[高级图] PCA 2D 散点图 → {path}")
    return path


# =============================================================================
# 9. 综合仪表盘 (Composite Dashboard) —— 6 个子图聚合
# =============================================================================
def composite_dashboard(X_test, y_test, mlp_proba, xgb_proba, lr_proba,
                        mlp_model, df_predictions, xgb_model, feature_names,
                        save_path=None):
    """
    把最关键的图表拼到一张 A3 横向大图里：
        [左上] 三模型 ROC 曲线对比
        [右上] 雷达图
        [左中] 小提琴图
        [右中] 流失漏斗
        [左下] 概率密度对比
        [右下] Top-10 特征重要性
    """
    _ensure()
    from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
    fig = plt.figure(figsize=(20, 13))

    # 2x3 网格
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    # ---------------- [0,0] ROC 曲线 ----------------
    ax = fig.add_subplot(gs[0, 0])
    probas = {"LR": lr_proba, "XGBoost": xgb_proba, "MLP": mlp_proba}
    colors = ["#4C78A8", "#72B7B2", "#E45756"]
    for (name, proba), color in zip(probas.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, color=color, linewidth=2.2,
                label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5)
    ax.set_xlabel("FPR", fontsize=10); ax.set_ylabel("TPR", fontsize=10)
    ax.set_title("① ROC Curves", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    # ---------------- [0,1] 雷达图 ----------------
    ax = fig.add_subplot(gs[0, 1], polar=True)
    categories = ["Accuracy", "AUC", "Precision", "Recall", "F1"]
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylim(0.5, 1.02)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels(["0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=8, color="gray")

    for i, (name, proba) in enumerate(probas.items()):
        y_pred = (proba >= 0.5).astype(int)
        vals = [accuracy_score(y_test, y_pred),
                roc_auc_score_fixed(y_test, proba),
                precision_score(y_test, y_pred, zero_division=0),
                recall_score(y_test, y_pred, zero_division=0),
                f1_score(y_test, y_pred, zero_division=0)]
        vals += vals[:1]
        color = colors[i]
        ax.plot(angles, vals, color=color, linewidth=2, marker="o",
                markersize=6, label=name)
        ax.fill(angles, vals, color=color, alpha=0.15)
    ax.set_title("② Model Comparison (Radar)", fontsize=12, fontweight="bold", y=1.08)
    ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.25, 1.15))

    # ---------------- [0,2] 漏斗图 ----------------
    ax = fig.add_subplot(gs[0, 2])
    total = len(y_test)
    high_risk = int((mlp_proba >= 0.7).sum())
    pred_churn = int((mlp_proba >= 0.5).sum())
    actual_churn = int(y_test.sum())
    stages_data = [
        ("Total", total, "#2c5282"),
        ("High-Risk", high_risk, "#4C78A8"),
        ("Predicted", pred_churn, "#F58518"),
        ("Actual", actual_churn, "#E45756"),
    ]
    max_v = stages_data[0][1]
    for i, (name, v, color) in enumerate(stages_data):
        w = 0.82 * (v / max_v)
        rect = FancyBboxPatch((0.5 - w/2, 0.9 - i*0.22 - 0.12),
                             w, 0.12, linewidth=1.2,
                             edgecolor="#333", facecolor=color, alpha=0.88,
                             boxstyle="round,pad=0.01,rounding_size=0.02",
                             mutation_aspect=2.5)
        ax.add_patch(rect)
        ax.text(0.5, 0.9 - i*0.22 - 0.06,
                f"{name}: {v:,} ({v/total*100:.1f}%)",
                ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("③ Churn Funnel", fontsize=12, fontweight="bold")

    # ---------------- [1,0] 小提琴图 ----------------
    ax = fig.add_subplot(gs[1, 0])
    df_v = pd.DataFrame({"Probability": mlp_proba,
                          "Label": ["Churn" if y == 1 else "Not Churn" for y in y_test]})
    sns.violinplot(x="Label", y="Probability", data=df_v,
                   palette=["#4C78A8", "#E45756"], inner="box",
                   linewidth=1.2, ax=ax)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xlabel(""); ax.set_ylabel("Churn Probability", fontsize=10)
    ax.set_title("④ Probability Distribution", fontsize=12, fontweight="bold")

    # ---------------- [1,1] 概率密度 ----------------
    ax = fig.add_subplot(gs[1, 1])
    sns.kdeplot(data=mlp_proba[y_test == 0], fill=True, color="#4C78A8",
                alpha=0.5, linewidth=2, label="Not Churn", ax=ax)
    sns.kdeplot(data=mlp_proba[y_test == 1], fill=True, color="#E45756",
                alpha=0.5, linewidth=2, label="Churn", ax=ax)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xlabel("Probability", fontsize=10); ax.set_ylabel("Density", fontsize=10)
    ax.set_title("⑤ Density by True Label", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.grid(alpha=0.2)

    # ---------------- [1,2] Top-10 特征重要性 ----------------
    ax = fig.add_subplot(gs[1, 2])
    importances = xgb_model.model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    top_feats = [feature_names[i] if i < len(feature_names) else f"f{i}"
                 for i in top_idx]
    top_vals = importances[top_idx]
    # 截断过长特征名
    top_feats = [(f[:18] + "..") if len(f) > 18 else f for f in top_feats]

    colors_bar = plt.cm.Blues_r(np.linspace(0.4, 0.9, 10))
    ax.barh(range(len(top_feats)), top_vals, color=colors_bar,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Importance (XGBoost Gain)", fontsize=10)
    ax.set_title("⑥ Top-10 Feature Importance", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    # 总标题
    fig.suptitle("Comprehensive Analysis Dashboard — Customer Churn Prediction",
                 fontsize=16, fontweight="bold", y=1.005)

    path = save_path or os.path.join(OUTPUT_DIR, "figA9_composite_dashboard.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close("all")
    print(f"[高级图] 综合仪表盘 → {path}")
    return path


def roc_auc_score_fixed(y_true, y_proba):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y_true, y_proba)


# =============================================================================
# 主入口：一键生成所有高级图
# =============================================================================
def generate_all_advanced_figures(X_test, y_test, df_raw_features,
                                   mlp_proba, lr_proba, xgb_proba,
                                   mlp_model, lr_model, xgb_model,
                                   df_predictions, feature_names,
                                   input_dim, metrics_dict):
    """
    按顺序生成所有高级图表。

    metrics_dict 格式：{"模型名": {"准确率 Accuracy": v, "AUC": v, ...}}
    """
    _ensure()
    print("\n" + "=" * 55)
    print("🎨  生成高级可视化图表 (Advanced Visualization)")
    print("=" * 55)

    paths = {}
    paths["radar"] = radar_chart(metrics_dict)
    paths["violin"] = violin_prob_distribution(df_predictions, y_test)
    paths["correlation"] = correlation_heatmap(df_raw_features, top_n=15)
    paths["funnel"] = funnel_churn_plot(y_test, mlp_proba)
    paths["calibration"] = calibration_curve(
        y_test, {"Logistic Regression": lr_proba,
                  "XGBoost": xgb_proba, "MLP": mlp_proba})
    paths["architecture"] = mlp_architecture(input_dim=input_dim,
                                               layers=(64, 32, 1))
    paths["kde"] = probability_hist_kde(y_test, mlp_proba)
    paths["pca"] = pca_scatter_2d(X_test, y_test)
    paths["dashboard"] = composite_dashboard(
        X_test, y_test, mlp_proba, xgb_proba, lr_proba,
        mlp_model, df_predictions, xgb_model, feature_names)

    print("=" * 55)
    print(f"✅  {len(paths)} 张高级图已生成 → {OUTPUT_DIR}")
    print("=" * 55)
    return paths
