#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估器：计算链路预测指标，汇总多数据集结果，输出报告。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  单次评估指标计算
# ------------------------------------------------------------------ #
def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """计算链路预测常用评估指标。

    Parameters
    ----------
    y_true  : 真实标签 (0/1)
    y_proba : 预测概率
    y_pred  : 二分类预测标签（若为 None 则用 threshold 计算）
    threshold : 分类阈值

    Returns
    -------
    dict : auc, ap, f1, precision, recall, accuracy, mcc
    """
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        f1_score, precision_score, recall_score,
        accuracy_score, matthews_corrcoef,
    )

    if y_pred is None:
        y_pred = (y_proba >= threshold).astype(int)

    metrics = {}

    # AUC-ROC
    try:
        metrics["auc"] = float(roc_auc_score(y_true, y_proba))
    except Exception:
        metrics["auc"] = float("nan")

    # Average Precision (AUC-PR)
    try:
        metrics["ap"] = float(average_precision_score(y_true, y_proba))
    except Exception:
        metrics["ap"] = float("nan")

    # F1
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    # Precision
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))

    # Recall
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    # Accuracy
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

    # MCC
    try:
        metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        metrics["mcc"] = float("nan")

    return metrics


# ------------------------------------------------------------------ #
#  多数据集结果汇总
# ------------------------------------------------------------------ #
class ExperimentEvaluator:
    """汇总多个时序数据集的评估结果，生成报告。

    Examples
    --------
    >>> evaluator = ExperimentEvaluator()
    >>> for ds in loader:
    ...     result = pipeline.evaluate(ds)
    ...     evaluator.add(result)
    >>> evaluator.print_summary()
    >>> evaluator.save_report("results/report.csv")
    """

    def __init__(self):
        self._results: List[Dict[str, Any]] = []

    def add(self, result: Dict[str, Any]):
        """添加一个数据集的评估结果（pipeline.evaluate() 的返回值）。"""
        self._results.append(result)

    def to_dataframe(self) -> pd.DataFrame:
        """将所有结果转换为 DataFrame（每行一个数据集，列为均值指标）。"""
        rows = []
        for r in self._results:
            row = {
                "dataset_id": r["dataset_id"],
                "test_year": r["test_year"],
                "sample_set_num": r["sample_set_num"],
            }
            for k, v in r["mean"].items():
                row[f"{k}_mean"] = round(v, 4)
            for k, v in r["std"].items():
                row[f"{k}_std"] = round(v, 4)
            rows.append(row)
        return pd.DataFrame(rows).sort_values("test_year")

    def print_summary(self, metrics: List[str] = None):
        """打印汇总表格。"""
        if not self._results:
            print("暂无评估结果。")
            return

        df = self.to_dataframe()
        if metrics is None:
            metrics = ["auc", "ap", "f1", "precision", "recall", "accuracy"]

        # 构建显示列
        display_cols = ["dataset_id", "test_year"]
        for m in metrics:
            mean_col = f"{m}_mean"
            std_col = f"{m}_std"
            if mean_col in df.columns:
                df[f"{m}"] = df.apply(
                    lambda row, mc=mean_col, sc=std_col:
                    f"{row[mc]:.4f}±{row[sc]:.4f}", axis=1
                )
                display_cols.append(m)

        print("\n" + "=" * 80)
        print("链路预测实验结果汇总")
        print("=" * 80)
        print(df[display_cols].to_string(index=False))
        print("=" * 80)

        # 总体均值
        print("\n总体均值（跨所有时序数据集）：")
        for m in metrics:
            mean_col = f"{m}_mean"
            if mean_col in df.columns:
                overall_mean = df[mean_col].mean()
                print(f"  {m:12s}: {overall_mean:.4f}")
        print()

    def save_report(self, path: str, include_detail: bool = True):
        """保存报告到 CSV 文件。

        Parameters
        ----------
        path : str
            输出文件路径（.csv）。
        include_detail : bool
            是否同时保存每个测试集的详细结果（path 替换后缀为 _detail.csv）。
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("汇总报告已保存：%s", path)

        if include_detail:
            detail_rows = []
            for r in self._results:
                for i, m in enumerate(r["metrics_list"]):
                    row = {
                        "dataset_id": r["dataset_id"],
                        "test_year": r["test_year"],
                        "sample_idx": i,
                    }
                    row.update(m)
                    detail_rows.append(row)
            detail_df = pd.DataFrame(detail_rows)
            detail_path = path.replace(".csv", "_detail.csv")
            detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
            logger.info("详细报告已保存：%s", detail_path)

    def plot_metrics_over_time(
        self,
        metrics: List[str] = None,
        save_path: Optional[str] = None,
    ):
        """绘制各指标随时间变化的折线图。"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
        except ImportError:
            logger.warning("matplotlib 未安装，跳过绘图。")
            return

        if not self._results:
            return

        if metrics is None:
            metrics = ["auc", "ap", "f1"]

        df = self.to_dataframe()
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
        if len(metrics) == 1:
            axes = [axes]

        for ax, m in zip(axes, metrics):
            mean_col = f"{m}_mean"
            std_col = f"{m}_std"
            if mean_col not in df.columns:
                continue
            years = df["test_year"].values
            means = df[mean_col].values
            stds = df[std_col].values
            ax.plot(years, means, marker="o", label=m)
            ax.fill_between(years, means - stds, means + stds, alpha=0.2)
            ax.set_title(m.upper())
            ax.set_xlabel("Test Year")
            ax.set_ylabel("Score")
            ax.set_xticks(years)
            ax.grid(True, alpha=0.3)

        plt.suptitle("链路预测指标随时间变化", fontsize=13)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("图表已保存：%s", save_path)
        plt.show()

    # ================================================================ #
    #  ★ 新增：特征重要性汇总（添加到 ExperimentEvaluator 类内部）2026-4-17
    # ================================================================ #
    
    def aggregate_feature_importance(self) -> Optional[pd.DataFrame]:
        """汇总所有数据集的特征重要性（取各数据集重要性的均值）。

        适用于多数据集实验，通过平均重要性得到更稳定的特征排名。

        Returns
        -------
        pd.DataFrame，列为 [rank, feature, importance_mean, importance_pct]
        若所有结果均无特征重要性，返回 None。

        Examples
        --------
        >>> evaluator = ExperimentEvaluator()
        >>> for ds in datasets:
        ...     result = pipeline.evaluate(ds)
        ...     evaluator.add(result)
        >>> agg_df = evaluator.aggregate_feature_importance()
        >>> print(agg_df.head(10))
        """
        imp_dfs = [
            r["feature_importance"]
            for r in self._results
            if r.get("feature_importance") is not None
        ]
        if not imp_dfs:
            logger.warning("所有结果均无特征重要性数据（模型可能不支持）。")
            return None

        # 以第一个 df 的特征列表为基准，对齐后求均值
        all_features = imp_dfs[0]["feature"].tolist()
        records = {}
        for feat in all_features:
            vals = []
            for df in imp_dfs:
                row = df[df["feature"] == feat]
                if not row.empty:
                    vals.append(float(row["importance"].iloc[0]))
            records[feat] = np.mean(vals) if vals else 0.0

        agg_df = pd.DataFrame(
            list(records.items()), columns=["feature", "importance_mean"]
        )
        agg_df = agg_df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
        agg_df["rank"] = agg_df.index + 1
        total = agg_df["importance_mean"].sum()
        agg_df["importance_pct"] = (
            (agg_df["importance_mean"] / total * 100).round(2) if total > 0 else 0.0
        )
        return agg_df[["rank", "feature", "importance_mean", "importance_pct"]]

    def print_feature_importance(self, top_n: int = 20):
        """打印跨数据集汇总的特征重要性排名。

        Parameters
        ----------
        top_n : int
            显示前 N 个特征，默认 20。

        Examples
        --------
        >>> evaluator.print_feature_importance(top_n=15)
        """
        df = self.aggregate_feature_importance()
        if df is None:
            print("无法获取特征重要性（模型不支持或尚未评估）。")
            return

        df = df.head(top_n)
        total = len(self.aggregate_feature_importance())

        print("\n" + "=" * 72)
        print(f"  特征重要性汇总排名（Top-{top_n} / 共 {total} 个特征，跨 {len(self._results)} 个数据集均值）")
        print("=" * 72)
        print(f"  {'排名':>4}  {'特征名':<40}  {'均值重要性':>12}  {'占比%':>8}")
        print("  " + "-" * 68)
        for _, row in df.iterrows():
            print(
                f"  {int(row['rank']):>4}  {row['feature']:<40}  "
                f"{row['importance_mean']:>12.4f}  {row['importance_pct']:>7.2f}%"
            )
        print("=" * 72 + "\n")

    def plot_feature_importance(
        self,
        top_n: int = 20,
        save_path: Optional[str] = None,
        figsize=(10, 8),
    ):
        """绘制跨数据集汇总的特征重要性条形图。

        Parameters
        ----------
        top_n     : 显示前 N 个特征。
        save_path : 图片保存路径（None 表示只展示不保存）。

        Examples
        --------
        >>> evaluator.plot_feature_importance(top_n=15, save_path="results/feat_imp.png")
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
        except ImportError:
            logger.warning("matplotlib 未安装，跳过绘图。")
            return

        df = self.aggregate_feature_importance()
        if df is None:
            print("无法获取特征重要性。")
            return

        df = df.head(top_n).iloc[::-1].reset_index(drop=True)  # 倒序，最重要的在最上方

        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.RdYlGn(df["importance_mean"] / df["importance_mean"].max())
        bars = ax.barh(df["feature"], df["importance_mean"],
                       color=colors, edgecolor="white", linewidth=0.5)

        for bar, (_, row) in zip(bars, df.iterrows()):
            ax.text(
                bar.get_width() * 1.01,
                bar.get_y() + bar.get_height() / 2,
                f"{row['importance_pct']:.1f}%",
                va="center", ha="left", fontsize=8, color="gray",
            )

        ax.set_xlabel("均值重要性得分", fontsize=11)
        ax.set_title(f"特征重要性排名（Top-{top_n}，跨数据集均值）",
                     fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("特征重要性图已保存：%s", save_path)

        plt.show()
