# -*- coding: utf-8 -*-
"""
职能A - 预测结果导出模块
把测试集客户的原始信息 + 流失概率 + 风险等级 打包成 CSV / Excel，
供职能B 的大模型分析与挽留方案生成使用。
"""
import os
import numpy as np
import pandas as pd


EXPORT_COLUMN_ORDER = [
    "State",
    "Account length",
    "Area code",
    "International plan",
    "Voice mail plan",
    "Number vmail messages",
    "Total day minutes",
    "Total day calls",
    "Total day charge",
    "Total eve minutes",
    "Total eve calls",
    "Total eve charge",
    "Total night minutes",
    "Total night calls",
    "Total night charge",
    "Total intl minutes",
    "Total intl calls",
    "Total intl charge",
    "Customer service calls",
    "Churn",
    "churn_probability",
    "risk_level",
]


def export_predictions_to_csv(df_raw, proba, output_path, true_labels=None):
    """将原始测试数据 + 模型预测结果合并导出。

    参数
    ----
    df_raw : pd.DataFrame
        测试集的原始（未经编码/标准化）数据
    proba : np.ndarray
        模型输出的流失概率 (0~1)
    output_path : str
        输出文件路径（.csv 或 .xlsx）
    true_labels : array-like, 可选
        真实流失标签，若 df_raw 中已包含 Churn 列可以不提供
    """
    df_out = df_raw.copy()

    if true_labels is not None:
        df_out["Churn"] = true_labels
    elif "Churn" not in df_out.columns:
        df_out["Churn"] = np.nan

    df_out["churn_probability"] = np.round(proba, 4)
    df_out["risk_level"] = pd.Series(proba).apply(
        lambda p: "高风险" if p >= 0.7 else ("中风险" if p >= 0.4 else "低风险")
    ).values

    # 对齐列顺序（缺失列补空）
    for col in EXPORT_COLUMN_ORDER:
        if col not in df_out.columns:
            df_out[col] = np.nan
    df_out = df_out[EXPORT_COLUMN_ORDER]

    # 按流失概率降序，方便高风险客户优先查看
    df_out = df_out.sort_values("churn_probability", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if output_path.endswith(".xlsx"):
        df_out.to_excel(output_path, index=False)
    else:
        df_out.to_csv(output_path, index=False, encoding="utf-8-sig")

    # 打印分布
    print("\n【预测结果分布】")
    print(df_out["risk_level"].value_counts().to_frame().rename(columns={"count": "客户数"}))
    print(f"\n高风险客户数量：{(df_out['risk_level'] == '高风险').sum()}")
    print(f"中风险客户数量：{(df_out['risk_level'] == '中风险').sum()}")
    print(f"低风险客户数量：{(df_out['risk_level'] == '低风险').sum()}")
    print(f"[保存] 预测结果已写入：{output_path} (共 {len(df_out)} 条)")

    return df_out


def build_customer_text(row):
    """把一条结构化记录转成自然语言描述，供职能B的大模型直接使用。"""
    return (
        f"客户基本信息：\n"
        f"- 所在州：{row['State']}\n"
        f"- 账户使用时长：{row['Account length']}个月\n"
        f"- 区号：{row['Area code']}\n\n"
        f"套餐服务信息：\n"
        f"- 国际套餐：{row['International plan']}\n"
        f"- 语音信箱套餐：{row['Voice mail plan']}\n"
        f"- 语音留言条数：{row['Number vmail messages']}条\n\n"
        f"消费行为数据：\n"
        f"- 白天通话：{row['Total day minutes']}分钟，{row['Total day calls']}次，费用{row['Total day charge']}美元\n"
        f"- 晚间通话：{row['Total eve minutes']}分钟，{row['Total eve calls']}次，费用{row['Total eve charge']}美元\n"
        f"- 夜间通话：{row['Total night minutes']}分钟，{row['Total night calls']}次，费用{row['Total night charge']}美元\n"
        f"- 国际通话：{row['Total intl minutes']}分钟，{row['Total intl calls']}次，费用{row['Total intl charge']}美元\n\n"
        f"售后行为数据：\n"
        f"- 客服呼叫次数：{row['Customer service calls']}次\n\n"
        f"模型预测结果：\n"
        f"- 流失概率：{row['churn_probability']:.2f}\n"
        f"- 风险等级：{row['risk_level']}\n"
    )


def preview_high_risk(df_out, top_n=5):
    """预览 TOP-N 高风险客户，供课堂汇报与人工抽查使用。"""
    top = df_out.head(top_n)
    print("\n" + "=" * 60)
    print(f"【预览】TOP {top_n} 高风险客户")
    print("=" * 60)
    for i, (_, row) in enumerate(top.iterrows(), 1):
        print(f"\n--- 客户 #{i} (流失概率={row['churn_probability']:.2f}, 真实流失={row['Churn']}) ---")
        print(build_customer_text(row))
    return top
