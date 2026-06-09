#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验构建器（ExperimentBuilder）

提供链式 API，用于灵活组合特征、模型、数据集，构建链路预测实验。

典型用法：
─────────────────────────────────────────────────────────────────────
# 1. 基础实验
builder = (
    ExperimentBuilder("exp_rf_base")
    .add_feature("weighted_common_neighbors")
    .add_feature("tfidf_cosine_similarity", text_fields=("title",))
    .set_model("random_forest", n_estimators=200)
    .set_all_datasets(loader)
)
pipeline = builder.build()

# 2. 特征融合对比实验（批量构建）
experiments = ExperimentBuilder.compare_features(
    base_builder=builder,
    feature_groups={
        "only_structural": ["weighted_common_neighbors", "pagerank_features"],
        "only_text":       ["tfidf_cosine_similarity"],
        "full":            ["weighted_common_neighbors", "pagerank_features",
                            "tfidf_cosine_similarity"],
    }
)

# 3. 模型融合对比实验
experiments = ExperimentBuilder.compare_models(
    base_builder=builder,
    models={"rf": ("random_forest", {}), "lgbm": ("lightgbm", {"n_estimators": 300})}
)
─────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import copy
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from lib.link.feature_config import FeatureConfig
from lib.link.data_loader import MetadataLoader, DatasetInfo
from lib.link.pipeline import LinkPredictionPipeline

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════ #
#  ExperimentBuilder
# ═══════════════════════════════════════════════════════════════════ #
class ExperimentBuilder:
    """链路预测实验构建器。

    Parameters
    ----------
    name : str
        实验名称，用于日志和结果标识。

    Notes
    -----
    所有 set_*/add_* 方法均返回 self，支持链式调用。
    """

    def __init__(self, name: str = "experiment"):
        self.name = name

        # ── 特征 ────────────────────────────────────────────────────
        self._feature_configs: List[FeatureConfig] = []

        # ── 模型 ────────────────────────────────────────────────────
        self._model_name: str = "lightgbm"
        self._model_params: Dict[str, Any] = {}

        # ── 数据集 ──────────────────────────────────────────────────
        self._datasets: List[DatasetInfo] = []

        # ── Pipeline 超参 ────────────────────────────────────────────
        self._calibrate_threshold: bool = True
        self._threshold_metric: str = "f1"
        self._val_ratio: float = 0.15
        self._threshold: Optional[float] = None   # 手动阈值（覆盖自适应）
        self._batch_size: int = 5000
        self._weighted_graph: bool = True

        # ── 论文数据加载器（文本特征需要）───────────────────────────
        self._paper_data_loader = None

    # ────────────────────────────────────────────────────────────────
    #  特征配置
    # ────────────────────────────────────────────────────────────────
    def add_feature(
        self,
        name: str,
        enabled: bool = True,
        **params,
    ) -> "ExperimentBuilder":
        """添加单个特征。

        Parameters
        ----------
        name    : 特征注册名（如 "adamic_adar"）
        enabled : 是否启用，默认 True
        **params: 特征超参数

        Examples
        --------
        >>> builder.add_feature("tfidf_cosine_similarity",
        ...                     text_fields=("title", "abstract"))
        >>> builder.add_feature("katz_similarity", beta=0.001)
        """
        # 若已存在同名特征，先移除再添加（更新语义）
        self._feature_configs = [
            fc for fc in self._feature_configs if fc.name != name
        ]
        self._feature_configs.append(
            FeatureConfig(name, params=params if params else {}, enabled=enabled)
        )
        return self

    def add_features(
        self,
        *names: str,
        **shared_params,
    ) -> "ExperimentBuilder":
        """批量添加多个特征（共享相同超参数，通常用于无参特征）。

        Examples
        --------
        >>> builder.add_features(
        ...     "jaccard_coefficient", "adamic_adar", "resource_allocation"
        ... )
        """
        for name in names:
            self.add_feature(name, **shared_params)
        return self

    def add_feature_config(self, fc: FeatureConfig) -> "ExperimentBuilder":
        """直接添加 FeatureConfig 对象。"""
        self._feature_configs = [
            c for c in self._feature_configs if c.name != fc.name
        ]
        self._feature_configs.append(fc)
        return self

    def remove_feature(self, name: str) -> "ExperimentBuilder":
        """移除指定特征。"""
        self._feature_configs = [
            fc for fc in self._feature_configs if fc.name != name
        ]
        return self

    def disable_feature(self, name: str) -> "ExperimentBuilder":
        """禁用指定特征（保留配置但不参与计算）。"""
        for fc in self._feature_configs:
            if fc.name == name:
                fc.enabled = False
        return self

    def enable_feature(self, name: str) -> "ExperimentBuilder":
        """启用指定特征。"""
        for fc in self._feature_configs:
            if fc.name == name:
                fc.enabled = True
        return self

    def clear_features(self) -> "ExperimentBuilder":
        """清空所有特征配置。"""
        self._feature_configs = []
        return self

    # ────────────────────────────────────────────────────────────────
    #  模型配置
    # ────────────────────────────────────────────────────────────────
    def set_model(
        self,
        model_name: str,
        **model_params,
    ) -> "ExperimentBuilder":
        """设置模型。

        Examples
        --------
        >>> builder.set_model("lightgbm", n_estimators=300, learning_rate=0.05)
        >>> builder.set_model("random_forest", n_estimators=200, max_depth=10)
        """
        self._model_name = model_name
        self._model_params = model_params
        return self

    def set_threshold(self, threshold: float) -> "ExperimentBuilder":
        """手动设置分类阈值（覆盖自适应校准结果）。

        Parameters
        ----------
        threshold : float, 范围 (0, 1)
        """
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"阈值必须在 (0, 1) 之间，当前值: {threshold}")
        self._threshold = threshold
        return self

    def set_calibration(
        self,
        enabled: bool = True,
        metric: str = "f1",
        val_ratio: float = 0.15,
    ) -> "ExperimentBuilder":
        """配置自适应阈值校准。

        Parameters
        ----------
        enabled   : 是否启用校准
        metric    : 校准指标（"f1", "accuracy", "precision", "recall"）
        val_ratio : 验证集比例
        """
        self._calibrate_threshold = enabled
        self._threshold_metric = metric
        self._val_ratio = val_ratio
        return self

    # ────────────────────────────────────────────────────────────────
    #  数据集配置
    # ────────────────────────────────────────────────────────────────
    def set_dataset(
        self,
        dataset: Union[DatasetInfo, str],
        loader: Optional["MetadataLoader"] = None,
    ) -> "ExperimentBuilder":
        """设置单个数据集（覆盖已有数据集列表）。

        Parameters
        ----------
        dataset : DatasetInfo 对象，或数据集 ID 字符串（需同时传入 loader）
        loader  : DatasetLoader，当 dataset 为字符串时必须提供
        """
        if isinstance(dataset, str):
            if loader is None:
                raise ValueError("dataset 为字符串时必须提供 loader")
            #dataset = loader.get(dataset)
            dataset = loader[dataset]
        self._datasets = [dataset]
        return self

    def set_datasets(
        self,
        datasets: Union[List[DatasetInfo], List[str]],
        loader: Optional["MetadataLoader"] = None,
    ) -> "ExperimentBuilder":
        """设置多个数据集。

        Parameters
        ----------
        datasets : DatasetInfo 列表，或数据集 ID 字符串列表
        loader   : DatasetLoader，当 datasets 为字符串列表时必须提供
        """
        if datasets and isinstance(datasets[0], str):
            if loader is None:
                raise ValueError("datasets 为字符串列表时必须提供 loader")
            #datasets = [loader.get(ds_id) for ds_id in datasets]
            datasets = [loader[ds_id] for ds_id in datasets]
        self._datasets = list(datasets)
        return self

    def set_all_datasets(
        self,
        loader: "MetadataLoader",
    ) -> "ExperimentBuilder":
        """设置 loader 中的所有数据集。"""
        self._datasets = loader.datasets #() # loader.all()
        return self

    def set_datasets_by_year(
        self,
        loader: "MetadataLoader",
        test_years: List[int],
    ) -> "ExperimentBuilder":
        """按测试年份筛选数据集。

        Examples
        --------
        >>> builder.set_datasets_by_year(loader, test_years=[2022, 2023])
        """
        self._datasets = [
            ds for ds in loader.datasets() #loader.all()
            if ds.test_year in test_years
        ]
        return self

    # ────────────────────────────────────────────────────────────────
    #  Pipeline 超参配置
    # ────────────────────────────────────────────────────────────────
    def set_batch_size(self, batch_size: int) -> "ExperimentBuilder":
        """设置特征提取批大小（控制内存）。"""
        self._batch_size = batch_size
        return self

    def set_weighted_graph(self, weighted: bool = True) -> "ExperimentBuilder":
        """是否使用带权图。"""
        self._weighted_graph = weighted
        return self

    def set_paper_data_loader(self, pdl) -> "ExperimentBuilder":
        """设置论文数据加载器（文本特征必须）。"""
        self._paper_data_loader = pdl
        return self

    # ────────────────────────────────────────────────────────────────
    #  构建
    # ────────────────────────────────────────────────────────────────
    def build(self) -> LinkPredictionPipeline:
        """构建并返回 LinkPredictionPipeline 实例。

        Returns
        -------
        LinkPredictionPipeline（未训练）
        """
        self._validate()
        pipeline = LinkPredictionPipeline(
            feature_configs=copy.deepcopy(self._feature_configs),
            model_name=self._model_name,
            model_params=copy.deepcopy(self._model_params),
            calibrate_threshold=self._calibrate_threshold,
            threshold_metric=self._threshold_metric,
            val_ratio=self._val_ratio,
            paper_data_loader=self._paper_data_loader,
            weighted_graph=self._weighted_graph,
            batch_size=self._batch_size,
        )
        return pipeline

    def build_and_fit(
        self,
        dataset: Optional[DatasetInfo] = None,
    ) -> LinkPredictionPipeline:
        """构建并在指定数据集上训练。

        Parameters
        ----------
        dataset : 若为 None，使用 self._datasets[0]
        """
        if dataset is None:
            if not self._datasets:
                raise RuntimeError("未设置数据集，请先调用 set_dataset()/set_all_datasets()")
            dataset = self._datasets[0]
        pipeline = self.build()
        pipeline.fit(dataset)
        if self._threshold is not None:
            pipeline.threshold = self._threshold
        return pipeline

    def run(
        self,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """在所有数据集上依次训练+评估，返回结果列表。

        Returns
        -------
        list of dict，每个 dict 包含 dataset_id、metrics 等信息
        """
        self._validate()
        if not self._datasets:
            raise RuntimeError("未设置数据集，请先调用 set_dataset()/set_all_datasets()")

        all_results = []
        for ds in self._datasets:
            logger.info("=" * 60)
            logger.info("[%s] 实验：%s", self.name, ds.dataset_id)
            pipeline = self.build()
            pipeline.fit(ds)
            if self._threshold is not None:
                pipeline.threshold = self._threshold
            result = pipeline.evaluate(ds, verbose=verbose)
            result["experiment"] = self.name
            all_results.append(result)

        return all_results

    # ────────────────────────────────────────────────────────────────
    #  校验
    # ────────────────────────────────────────────────────────────────
    def _validate(self):
        active = [fc for fc in self._feature_configs if fc.enabled]
        if not active:
            raise RuntimeError("未配置任何启用的特征，请先调用 add_feature()")
        if not self._model_name:
            raise RuntimeError("未配置模型，请先调用 set_model()")

    # ────────────────────────────────────────────────────────────────
    #  查看配置（summary）
    # ────────────────────────────────────────────────────────────────
    def summary(self) -> str:
        """返回当前实验配置的可读摘要字符串。"""
        lines = [
            f"╔══ 实验配置：{self.name} ══",
            f"║",
            f"║  【模型】",
            f"║    名称       : {self._model_name}",
            f"║    参数       : {self._model_params or '(默认)'}",
            f"║    阈值校准   : {'开启' if self._calibrate_threshold else '关闭'}"
            + (f"（metric={self._threshold_metric}, val_ratio={self._val_ratio}）"
               if self._calibrate_threshold else ""),
            f"║    手动阈值   : {self._threshold if self._threshold else '(自适应)'}",
            f"║",
            f"║  【特征】（共 {len(self._feature_configs)} 个）",
        ]
        for fc in self._feature_configs:
            status = "✓" if fc.enabled else "✗"
            param_str = f"  params={fc.params}" if fc.params else ""
            lines.append(f"║    [{status}] {fc.name}{param_str}")

        lines += [
            f"║",
            f"║  【数据集】（共 {len(self._datasets)} 个）",
        ]
        for ds in self._datasets:
            lines.append(
                f"║    - {ds.dataset_id}"
                f"  (test_year={ds.test_year}, sets={ds.sample_set_num})"
            )

        lines += [
            f"║",
            f"║  【Pipeline 超参】",
            f"║    batch_size    : {self._batch_size}",
            f"║    weighted_graph: {self._weighted_graph}",
            f"║    paper_loader  : {'已设置' if self._paper_data_loader else '未设置'}",
            f"╚{'═' * (len(self.name) + 12)}",
        ]
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"ExperimentBuilder(name={self.name!r}, "
            f"features={[fc.name for fc in self._feature_configs]}, "
            f"model={self._model_name}, "
            f"datasets={len(self._datasets)})"
        )

    # ────────────────────────────────────────────────────────────────
    #  克隆
    # ────────────────────────────────────────────────────────────────
    def clone(self, new_name: Optional[str] = None) -> "ExperimentBuilder":
        """深拷贝当前构建器，用于派生实验。

        Examples
        --------
        >>> exp_lgbm = builder.clone("exp_lgbm").set_model("lightgbm")
        """
        new = copy.deepcopy(self)
        if new_name:
            new.name = new_name
        return new

    # ────────────────────────────────────────────────────────────────
    #  静态工厂方法：批量对比实验
    # ────────────────────────────────────────────────────────────────
    @staticmethod
    def compare_features(
        base_builder: "ExperimentBuilder",
        feature_groups: Dict[str, List[Union[str, FeatureConfig]]],
    ) -> Dict[str, "ExperimentBuilder"]:
        """基于同一基础配置，生成多组特征对比实验。

        Parameters
        ----------
        base_builder   : 基础构建器（模型、数据集等配置会被继承）
        feature_groups : {实验名: [特征名列表]}

        Returns
        -------
        dict of {实验名: ExperimentBuilder}

        Examples
        --------
        >>> experiments = ExperimentBuilder.compare_features(
        ...     base_builder=builder,
        ...     feature_groups={
        ...         "structural_only": ["adamic_adar", "pagerank_features"],
        ...         "text_only":       ["tfidf_cosine_similarity"],
        ...         "full_features":   ["adamic_adar", "pagerank_features",
        ...                             "tfidf_cosine_similarity"],
        ...     }
        ... )
        """
        result = {}
        for exp_name, features in feature_groups.items():
            b = base_builder.clone(exp_name).clear_features()
            for f in features:
                if isinstance(f, FeatureConfig):
                    b.add_feature_config(f)
                else:
                    b.add_feature(f)
            result[exp_name] = b
        return result

    @staticmethod
    def compare_models(
        base_builder: "ExperimentBuilder",
        models: Dict[str, Tuple[str, Dict[str, Any]]],
    ) -> Dict[str, "ExperimentBuilder"]:
        """基于同一特征配置，生成多组模型对比实验。

        Parameters
        ----------
        base_builder : 基础构建器（特征、数据集等配置会被继承）
        models       : {实验名: (模型名, 模型参数dict)}

        Returns
        -------
        dict of {实验名: ExperimentBuilder}

        Examples
        --------
        >>> experiments = ExperimentBuilder.compare_models(
        ...     base_builder=builder,
        ...     models={
        ...         "rf_200":   ("random_forest", {"n_estimators": 200}),
        ...         "lgbm_300": ("lightgbm",      {"n_estimators": 300}),
        ...         "lgbm_lr":  ("lightgbm",      {"n_estimators": 300,
        ...                                         "learning_rate": 0.01}),
        ...     }
        ... )
        """
        result = {}
        for exp_name, (model_name, model_params) in models.items():
            b = base_builder.clone(exp_name).set_model(model_name, **model_params)
            result[exp_name] = b
        return result

    @staticmethod
    def compare_thresholds(
        base_builder: "ExperimentBuilder",
        thresholds: List[float],
    ) -> Dict[str, "ExperimentBuilder"]:
        """生成多组阈值对比实验（不重新训练，仅改变预测阈值）。

        Examples
        --------
        >>> experiments = ExperimentBuilder.compare_thresholds(
        ...     base_builder=builder,
        ...     thresholds=[0.2, 0.3, 0.4, 0.5]
        ... )
        """
        result = {}
        for t in thresholds:
            name = f"{base_builder.name}_thr{t:.2f}"
            b = base_builder.clone(name).set_threshold(t)
            result[name] = b
        return result

"""
from lib.link.experiment_builder import ExperimentBuilder

# ── 1. 基础实验 ─────────────────────────────────────────────────────
builder = (
    ExperimentBuilder("exp_base")
    .add_features("weighted_common_neighbors", "adamic_adar",
                  "pagerank_features", "svd_similarity")
    .add_feature("tfidf_cosine_similarity",
                 text_fields=("title", "abstract"))
    .set_model("lightgbm", n_estimators=300)
    .set_paper_data_loader(paper_loader)
    .set_all_datasets(loader)
)

# 查看配置
print(builder.summary())

# ── 2. 特征融合对比 ──────────────────────────────────────────────────
exps = ExperimentBuilder.compare_features(builder, {
    "structural": ["weighted_common_neighbors", "adamic_adar"],
    "text_only":  ["tfidf_cosine_similarity"],
    "full":       ["weighted_common_neighbors", "adamic_adar",
                   "tfidf_cosine_similarity", "pagerank_features"],
})

# ── 3. 模型对比 ──────────────────────────────────────────────────────
exps = ExperimentBuilder.compare_models(builder, {
    "rf":   ("random_forest", {"n_estimators": 200}),
    "lgbm": ("lightgbm",      {"n_estimators": 300, "learning_rate": 0.05}),
})

# ── 4. 运行所有对比实验 ──────────────────────────────────────────────
all_results = {}
for name, exp in exps.items():
    all_results[name] = exp.run()

# ── 单数据集：训练后自动打印 Top-10 特征重要性 ──────────────────────
pipeline = builder.build()
pipeline.fit(dataset)          # ← fit() 完成后自动打印 Top-10
pipeline.evaluate(dataset)     # ← evaluate() 也会打印 Top-10

# ── 手动调用更多功能 ─────────────────────────────────────────────────
pipeline.print_feature_importance(top_n=20)       # 打印 Top-20 表格
pipeline.plot_feature_importance(top_n=15)        # 绘制条形图
pipeline.save_feature_importance("results/fi.csv") # 保存 CSV
df = pipeline.get_feature_importance(top_n=10)    # 获取 DataFrame

# ── 多数据集：通过 ExperimentEvaluator 汇总 ──────────────────────────
evaluator = ExperimentEvaluator()
for ds in datasets:
    result = pipeline.evaluate(ds)
    evaluator.add(result)

evaluator.print_feature_importance(top_n=20)      # 跨数据集均值排名
evaluator.plot_feature_importance(top_n=15)       # 跨数据集均值图

    

## 设计亮点说明

| 特性 | 说明 |
|---|---|
| **链式调用** | 所有 `set_*/add_*` 返回 `self`，支持流式构建 |
| **`clone()`** | 深拷贝派生实验，互不干扰 |
| **`compare_features/models/thresholds`** | 一行代码生成批量对比实验 |
| **`summary()`** | 可视化查看完整实验配置 |
| **`build()` vs `run()`** | `build()` 只创建 pipeline，`run()` 直接训练+评估所有数据集 |
| **手动阈值覆盖** | `set_threshold()` 可覆盖自适应校准结果 |

"""