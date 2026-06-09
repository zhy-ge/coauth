#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
链路预测训练/预测流水线。

核心流程：
  1. 加载数据集（图 + 训练样本）
  2. 绑定特征到图（只使用训练集截止年份的数据，无泄露）
  3. 提取训练特征矩阵
  4. 训练模型（可选：自适应阈值校准）
  5. 对测试集提取特征并评估
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from lib.link.data_loader import DatasetInfo, PaperDataLoader
from lib.link.graph_builder import GraphBuilder
from lib.link.feature_base import BaseFeature, get_feature_class
from lib.link.model_base import BaseModel, get_model_class
from lib.link.feature_config import FeatureConfig

logger = logging.getLogger(__name__)

'''
# ------------------------------------------------------------------ #
#  特征配置项
# ------------------------------------------------------------------ #
class FeatureConfig:
    """描述一个特征的配置。

    Parameters
    ----------
    name : str
        注册的特征名称（如 "common_neighbors"）。
    params : dict
        特征超参数。
    enabled : bool
        是否启用该特征，默认 True。

    Examples
    --------
    >>> FeatureConfig("adamic_adar")
    >>> FeatureConfig("katz_similarity", params={"beta": 0.001, "max_power": 3})
    >>> FeatureConfig("tfidf_cosine_similarity", params={"text_fields": ("title",)})
    >>> FeatureConfig("pagerank_features", params={"alpha": 0.85}, enabled=False)
    """

    def __init__(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
    ):
        self.name = name
        self.params = params or {}
        self.enabled = enabled

    def build(self) -> BaseFeature:
        """实例化特征对象。"""
        cls = get_feature_class(self.name)
        return cls(**self.params)

    def __repr__(self):
        status = "✓" if self.enabled else "✗"
        return f"FeatureConfig[{status}](name={self.name}, params={self.params})"
'''

# ------------------------------------------------------------------ #
#  流水线
# ------------------------------------------------------------------ #
class LinkPredictionPipeline:
    """链路预测完整流水线。

    Parameters
    ----------
    feature_configs : list of FeatureConfig
        要使用的特征列表。
    model_name : str
        模型名称（如 "random_forest", "lightgbm"）。
    model_params : dict
        模型超参数。
    calibrate_threshold : bool, default True
        是否在验证集上自适应校准分类阈值。
    threshold_metric : str, default "f1"
        阈值校准使用的指标（"f1", "accuracy", "precision", "recall"）。
    val_ratio : float, default 0.15
        从训练集中划分验证集的比例（用于阈值校准）。
    paper_data_loader : PaperDataLoader, optional
        论文数据加载器（文本特征需要）。
        注意：传入全量数据即可，pipeline 内部会按 cutoff_year 自动过滤。
    weighted_graph : bool, default True
        是否使用带权图。
    batch_size : int, default 5000
        特征提取的批大小（控制内存）。
    """

    def __init__(
        self,
        feature_configs: List[FeatureConfig],
        model_name: str = "lightgbm",
        model_params: Optional[Dict[str, Any]] = None,
        calibrate_threshold: bool = True,
        threshold_metric: str = "f1",
        val_ratio: float = 0.15,
        paper_data_loader: Optional[PaperDataLoader] = None,
        weighted_graph: bool = True,
        batch_size: int = 5000,
    ):
        self.feature_configs = [fc for fc in feature_configs if fc.enabled]
        self.model_name = model_name
        self.model_params = model_params or {}
        self.calibrate_threshold = calibrate_threshold
        self.threshold_metric = threshold_metric
        self.val_ratio = val_ratio
        self.paper_data_loader = paper_data_loader
        self.weighted_graph = weighted_graph
        self.batch_size = batch_size

        self._features: List[BaseFeature] = []
        self._model: Optional[BaseModel] = None
        self._graph = None
        self._feature_names: List[str] = []
        
        # ★ 新增：特征重要性存储
        self._feature_importance_df: Optional[pd.DataFrame] = None

    # ---------------------------------------------------------------- #
    #  图构建
    # ---------------------------------------------------------------- #
    def _build_graph(self, dataset_info: DatasetInfo):
        logger.info("[%s] 构建训练图...", dataset_info.dataset_id)
        edges_df = dataset_info.load_train_edges()
        builder = GraphBuilder(weighted=self.weighted_graph)
        self._graph = builder.build_fast(edges_df)
        logger.info(
            "[%s] 图构建完成：nodes=%d, edges=%d",
            dataset_info.dataset_id,
            self._graph.number_of_nodes(),
            self._graph.number_of_edges(),
        )

    # ---------------------------------------------------------------- #
    #  特征绑定（防泄露核心）
    # ---------------------------------------------------------------- #
    def _bind_features(self, dataset_info: DatasetInfo):
        """实例化并绑定所有特征到训练图。

        ★ 防数据泄露 ★
        论文数据按 cutoff_year 过滤后才传入特征，
        确保文本特征只使用截止到训练集时间点的论文信息。
        """
        logger.info("[%s] 绑定特征（cutoff_year=%d）...",
                    dataset_info.dataset_id, dataset_info.cutoff_year)
        self._features = []
        self._feature_names = []

        # ── 准备论文数据（按截止年份过滤，防止数据泄露）──────────────
        paper_extra: Dict[str, Any] = {}
        if self.paper_data_loader is not None:
            logger.info(
                "[%s] 过滤论文数据（year <= %d）...",
                dataset_info.dataset_id, dataset_info.cutoff_year,
            )
            filtered_pdl = self.paper_data_loader.filter_by_year(
                dataset_info.cutoff_year
            )
            paper_extra = {
                "papers_df":       filtered_pdl.load_papers(),
                "paper_author_df": filtered_pdl.load_paper_author(),
                "paper_text_df":   filtered_pdl.load_paper_text(),
                "cutoff_year":     dataset_info.cutoff_year,  # 传入供二次校验
            }

        # ── 逐个绑定特征 ─────────────────────────────────────────────
        for fc in tqdm(self.feature_configs, desc="绑定特征", ncols=80):
            feat = fc.build()
            # 文本特征（覆盖了 bind_graph 签名）需要额外数据
            if paper_extra and hasattr(feat.bind_graph, "__func__"):
                # 尝试传入论文数据，不支持的特征会忽略多余参数
                try:
                    feat.bind_graph(self._graph, **paper_extra)
                except TypeError:
                    feat.bind_graph(self._graph)
            elif paper_extra:
                try:
                    feat.bind_graph(self._graph, **paper_extra)
                except TypeError:
                    feat.bind_graph(self._graph)
            else:
                feat.bind_graph(self._graph)

            self._features.append(feat)
            self._feature_names.extend(feat._column_names())
            logger.debug(
                "  特征 '%s' 绑定完成，维度=%d", fc.name, feat.feature_dim
            )

        logger.info(
            "[%s] 特征绑定完成：%d 个特征，总维度=%d",
            dataset_info.dataset_id,
            len(self._features),
            len(self._feature_names),
        )

    # ---------------------------------------------------------------- #
    #  特征提取（分批，控制内存）
    # ---------------------------------------------------------------- #
    def _extract_features(
        self,
        pairs: List[Tuple],
        desc: str = "提取特征",
    ) -> np.ndarray:
        """批量提取特征矩阵。

        Parameters
        ----------
        pairs : list of (node1, node2)
        desc  : 进度条描述

        Returns
        -------
        np.ndarray, shape (n_pairs, total_feature_dim)
        """
        n = len(pairs)
        total_dim = sum(f.feature_dim for f in self._features)
        result = np.zeros((n, total_dim), dtype=np.float32)

        for start in tqdm(
            range(0, n, self.batch_size),
            desc=desc,
            ncols=80,
            leave=False,
        ):
            batch = pairs[start: start + self.batch_size]
            col_offset = 0
            for feat in self._features:
                arr = feat.compute(batch)
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                end_col = col_offset + feat.feature_dim
                result[start: start + len(batch), col_offset:end_col] = arr
                col_offset = end_col

        return result

    # ================================================================ #
    #  ★ 新增方法 1：内部提取特征重要性
    # ================================================================ #
    def _compute_feature_importance(self) -> Optional[pd.DataFrame]:
        """从已训练模型中提取特征重要性，生成排序 DataFrame。

        支持：LightGBM、RandomForest、GradientBoosting
        （即实现了 feature_importances() 方法的模型）。

        Returns
        -------
        pd.DataFrame，列为 [rank, feature, importance, importance_pct]
        按重要性降序排列。若模型不支持，返回 None。
        """
        if self._model is None:
            return None

        if not hasattr(self._model, "feature_importances"):
            logger.debug("模型 %s 不支持 feature_importances()，跳过。",
                         self._model.__class__.__name__)
            return None

        try:
            importances = self._model.feature_importances()
        except Exception as e:
            logger.warning("提取特征重要性失败：%s", e)
            return None

        if importances is None or len(importances) == 0:
            return None

        feature_names = self._feature_names
        if len(feature_names) != len(importances):
            logger.warning(
                "特征名数量(%d)与重要性数组长度(%d)不匹配，使用索引代替。",
                len(feature_names), len(importances),
            )
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        df = pd.DataFrame({
            "feature":    feature_names,
            "importance": importances,
        })
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1

        # 归一化为百分比
        total = df["importance"].sum()
        df["importance_pct"] = (df["importance"] / total * 100).round(2) if total > 0 else 0.0

        # 调整列顺序
        df = df[["rank", "feature", "importance", "importance_pct"]]

        logger.info(
            "特征重要性提取完成，共 %d 个特征。Top-5：%s",
            len(df), df.head(5)["feature"].tolist(),
        )
        return df

    # ================================================================ #
    #  ★ 新增方法 2：打印特征重要性（控制台友好输出）
    # ================================================================ #
    def print_feature_importance(self, top_n: int = 20):
        """在控制台打印特征重要性排名表格。

        Parameters
        ----------
        top_n : int
            显示前 N 个特征，默认 20。

        Examples
        --------
        >>> pipeline.fit(dataset)
        >>> pipeline.print_feature_importance(top_n=15)
        """
        if self._feature_importance_df is None:
            print("特征重要性尚未计算，请先调用 fit()，或当前模型不支持特征重要性。")
            return

        df = self._feature_importance_df.head(top_n)
        total_features = len(self._feature_importance_df)

        print("\n" + "=" * 72)
        print(f"  特征重要性排名（Top-{top_n} / 共 {total_features} 个特征）")
        print("=" * 72)
        print(f"  {'排名':>4}  {'特征名':<40}  {'重要性':>10}  {'占比%':>8}")
        print("  " + "-" * 68)
        for _, row in df.iterrows():
            print(
                f"  {int(row['rank']):>4}  {row['feature']:<40}  "
                f"{row['importance']:>10.4f}  {row['importance_pct']:>7.2f}%"
            )
        print("=" * 72 + "\n")

    # ================================================================ #
    #  ★ 新增方法 3：获取特征重要性（公开接口）
    # ================================================================ #
    def get_feature_importance(
        self,
        top_n: Optional[int] = None,
        as_dict: bool = False,
    ) -> Optional[Union[pd.DataFrame, Dict[str, float]]]:
        """获取特征重要性排序结果。

        Parameters
        ----------
        top_n   : 返回前 N 个特征，None 表示返回全部。
        as_dict : True 时返回 {feature_name: importance} 字典。

        Returns
        -------
        pd.DataFrame 或 dict，若模型不支持则返回 None。

        Examples
        --------
        >>> df = pipeline.get_feature_importance(top_n=10)
        >>> d  = pipeline.get_feature_importance(as_dict=True)
        """
        if self._feature_importance_df is None:
            logger.warning("特征重要性尚未计算，请先调用 fit()。")
            return None

        df = self._feature_importance_df
        if top_n is not None:
            df = df.head(top_n)

        if as_dict:
            return dict(zip(df["feature"], df["importance"]))
        return df.copy()

    # ================================================================ #
    #  ★ 新增方法 4：绘制特征重要性条形图
    # ================================================================ #
    def plot_feature_importance(
        self,
        top_n: int = 20,
        save_path: Optional[str] = None,
        figsize: Tuple = (10, 8),
        title: str = "特征重要性排名",
    ):
        """绘制特征重要性水平条形图。

        Parameters
        ----------
        top_n     : 显示前 N 个特征。
        save_path : 图片保存路径（None 表示只展示不保存）。
        figsize   : 图片尺寸。
        title     : 图标题。

        Examples
        --------
        >>> pipeline.plot_feature_importance(top_n=15, save_path="results/feat_imp.png")
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
        except ImportError:
            logger.warning("matplotlib 未安装，跳过绘图。")
            return

        if self._feature_importance_df is None:
            print("特征重要性尚未计算，请先调用 fit()。")
            return

        df = self._feature_importance_df.head(top_n).copy()
        df = df.iloc[::-1].reset_index(drop=True)  # 倒序，最重要的在最上方

        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.RdYlGn(df["importance"] / df["importance"].max())
        bars = ax.barh(df["feature"], df["importance"],
                       color=colors, edgecolor="white", linewidth=0.5)

        # 在条形末端标注百分比
        for bar, (_, row) in zip(bars, df.iterrows()):
            ax.text(
                bar.get_width() * 1.01,
                bar.get_y() + bar.get_height() / 2,
                f"{row['importance_pct']:.1f}%",
                va="center", ha="left", fontsize=8, color="gray",
            )

        ax.set_xlabel("重要性得分", fontsize=11)
        ax.set_title(f"{title}（Top-{top_n}）", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("特征重要性图已保存：%s", save_path)

        plt.show()

    # ================================================================ #
    #  ★ 新增方法 5：保存特征重要性到 CSV
    # ================================================================ #
    def save_feature_importance(self, path: str):
        """将特征重要性保存到 CSV 文件。

        Examples
        --------
        >>> pipeline.save_feature_importance("results/feature_importance.csv")
        """
        if self._feature_importance_df is None:
            logger.warning("特征重要性尚未计算，无法保存。")
            return
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self._feature_importance_df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("特征重要性已保存：%s", path)


    # ---------------------------------------------------------------- #
    #  训练（原有逻辑 + ★ 新增特征重要性提取）
    # ---------------------------------------------------------------- #
    def fit(self, dataset_info: DatasetInfo) -> "LinkPredictionPipeline":
        """在指定数据集上训练模型。"""
        from lib.link.utils import timer, log_memory

        logger.info("=" * 60)
        logger.info("开始训练：%s", dataset_info.dataset_id)
        logger.info("=" * 60)

        with timer("图构建"):
            self._build_graph(dataset_info)
        log_memory("图构建后")

        with timer("特征绑定"):
            self._bind_features(dataset_info)
        log_memory("特征绑定后")

        # 加载训练样本
        train_df = dataset_info.load_train_samples()
        #pairs = list(zip(train_df["node1"], train_df["node2"]))
        pairs = list(zip(train_df["node_u"], train_df["node_v"]))
        y = train_df["label"].values.astype(int)

        with timer("训练特征提取"):
            X = self._extract_features(pairs, desc="提取训练特征")
        log_memory("特征提取后")

        logger.info(
            "[%s] 特征矩阵形状：%s，正样本=%d，负样本=%d",
            dataset_info.dataset_id, X.shape,
            (y == 1).sum(), (y == 0).sum(),
        )

        # 划分验证集（用于阈值校准）
        if self.calibrate_threshold and self.val_ratio > 0:
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y,
                test_size=self.val_ratio,
                random_state=42,
                stratify=y,
            )
            logger.info(
                "[%s] 训练集=%d，验证集=%d",
                dataset_info.dataset_id, len(X_train), len(X_val),
            )
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None

        # 训练模型
        model_cls = get_model_class(self.model_name)
        self._model = model_cls(**self.model_params)

        with timer("模型训练"):
            if X_val is not None:
                try:
                    self._model.fit(X_train, y_train, eval_set=(X_val, y_val))
                except TypeError:
                    self._model.fit(X_train, y_train)
            else:
                self._model.fit(X_train, y_train)

        # 自适应阈值校准
        if self.calibrate_threshold and X_val is not None:
            self._model.calibrate_threshold(
                X_val, y_val,
                metric=self.threshold_metric,
            )

        # ★ 新增：训练完成后立即提取特征重要性 （不用打印 Top-10）
        self._feature_importance_df = self._compute_feature_importance()
        #if self._feature_importance_df is not None:
        #    self.print_feature_importance(top_n=10)

        logger.info(
            "[%s] 训练完成，阈值=%.4f",
            dataset_info.dataset_id, self._model.threshold,
        )
        return self

    # ---------------------------------------------------------------- #
    #  预测
    # ---------------------------------------------------------------- #
    def predict(
        self,
        pairs: List[Tuple],
        return_proba: bool = False,
    ) -> np.ndarray:
        """对给定边对进行预测。

        Parameters
        ----------
        pairs : list of (node1, node2)
        return_proba : bool
            True 返回概率，False 返回二分类标签。
        """
        if self._model is None:
            raise RuntimeError("模型尚未训练，请先调用 fit()。")
        X = self._extract_features(pairs, desc="预测特征提取")
        if return_proba:
            return self._model.predict_proba(X)
        return self._model.predict(X)

    def predict_dataframe(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """对测试 DataFrame 预测，返回附带预测结果的 DataFrame。"""
        #pairs = list(zip(test_df["node1"], test_df["node2"]))
        pairs = list(zip(test_df["node_u"], test_df["node_v"]))
        proba = self.predict(pairs, return_proba=True)
        pred = (proba >= self._model.threshold).astype(int)
        result = test_df.copy()
        result["proba"] = proba
        result["pred"] = pred
        return result

    # ---------------------------------------------------------------- #
    #  评估（单个测试集）（原有逻辑 + ★ 新增附带特征重要性到返回结果）
    # ---------------------------------------------------------------- #
    def evaluate_one(
        self,
        test_df: pd.DataFrame,
        dataset_id: str = "",
        sample_idx: int = 0,
    ) -> Dict[str, float]:
        """评估单个测试集，返回指标字典。"""
        from lib.link.evaluator import compute_metrics
        #pairs = list(zip(test_df["node1"], test_df["node2"]))
        pairs = list(zip(test_df["node_u"], test_df["node_v"]))
        y_true = test_df["label"].values.astype(int)
        proba = self.predict(pairs, return_proba=True)
        pred = (proba >= self._model.threshold).astype(int)
        metrics = compute_metrics(y_true, proba, pred)
        logger.debug(
            "[%s] sample%d: AUC=%.4f, F1=%.4f, AP=%.4f",
            dataset_id, sample_idx,
            metrics["auc"], metrics["f1"], metrics["ap"],
        )
        return metrics

    # ---------------------------------------------------------------- #
    #  评估（所有测试集，返回汇总统计）
    # ---------------------------------------------------------------- #
    def evaluate(
        self,
        dataset_info: DatasetInfo,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """在所有测试集上评估，返回均值±标准差。

        Returns
        -------
        dict : {
            "dataset_id"    : str,
            "test_year"     : int,
            "sample_set_num": int,
            "metrics_list"  : list of dict,
            "mean"          : dict,
            "std"           : dict,
        }
        """
        logger.info(
            "[%s] 开始评估（%d 个测试集）...",
            dataset_info.dataset_id, dataset_info.sample_set_num,
        )

        metrics_list = []
        for i in tqdm(
            range(dataset_info.sample_set_num),
            desc=f"评估 {dataset_info.dataset_id}",
            ncols=80,
        ):
            test_df = dataset_info.load_test_samples(i)
            m = self.evaluate_one(test_df, dataset_info.dataset_id, i)
            metrics_list.append(m)

        keys = list(metrics_list[0].keys())
        mean_metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}
        std_metrics  = {k: float(np.std( [m[k] for m in metrics_list])) for k in keys}

        result = {
            "dataset_id":     dataset_info.dataset_id,
            "test_year":      dataset_info.test_year,
            "sample_set_num": dataset_info.sample_set_num,
            "metrics_list":   metrics_list,
            "mean":           mean_metrics,
            "std":            std_metrics,
            # ★ 新增：将特征重要性附带到评估结果中
            "feature_importance":  self._feature_importance_df.copy()
                                   if self._feature_importance_df is not None else None,
        }

        if verbose:
            lines = [f"\n[{dataset_info.dataset_id}] 评估结果（mean ± std）："]
            for k in keys:
                lines.append(f"  {k:12s}: {mean_metrics[k]:.4f} ± {std_metrics[k]:.4f}")
            logger.info("\n".join(lines))

        return result


    # ---------------------------------------------------------------- #
    #  模型持久化
    # ---------------------------------------------------------------- #
    def save(self, save_dir: str, dataset_id: str = ""):
        """保存模型和特征对象到目录。"""
        import pickle
        os.makedirs(save_dir, exist_ok=True)
        prefix = f"{dataset_id}_" if dataset_id else ""
        model_path = os.path.join(save_dir, f"{prefix}model.pkl")
        feat_path  = os.path.join(save_dir, f"{prefix}features.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(self._model, f)
        with open(feat_path, "wb") as f:
            pickle.dump(self._features, f)
        logger.info("已保存模型：%s", model_path)
        logger.info("已保存特征：%s", feat_path)

    def load(self, save_dir: str, dataset_id: str = ""):
        """从目录加载模型和特征对象。"""
        import pickle
        prefix = f"{dataset_id}_" if dataset_id else ""
        model_path = os.path.join(save_dir, f"{prefix}model.pkl")
        feat_path  = os.path.join(save_dir, f"{prefix}features.pkl")
        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(feat_path, "rb") as f:
            self._features = pickle.load(f)
        logger.info("已加载模型：%s", model_path)

    # ---------------------------------------------------------------- #
    #  属性
    # ---------------------------------------------------------------- #
    @property
    def feature_names(self) -> List[str]:
        return self._feature_names

    @property
    def model(self) -> Optional[BaseModel]:
        return self._model

    @property
    def threshold(self) -> float:
        return self._model.threshold if self._model else 0.5
    
    @threshold.setter
    def threshold(self, value: float):
        if not 0.0 < value < 1.0:
            raise ValueError(f"阈值必须在 (0, 1) 之间，当前值: {value}")
        logger.info("手动设置阈值: %.4f → %.4f", self._model.threshold, value)
        self._model.threshold = value
    
    @property
    def feature_importance(self) -> Optional[pd.DataFrame]:
        """直接访问特征重要性 DataFrame（只读属性）。"""
        return self._feature_importance_df.copy() if self._feature_importance_df is not None else None


