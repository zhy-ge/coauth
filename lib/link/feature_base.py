#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征基类与特征注册装饰器
所有特征类继承 BaseFeature，通过 @register_feature("name") 注册
"""
from __future__ import annotations
import abc
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  全局特征注册表
# ------------------------------------------------------------------ #
_FEATURE_REGISTRY: Dict[str, type] = {}


def register_feature(name: str):
    """装饰器：将特征类注册到全局注册表。

    用法::
        @register_feature("common_neighbors")
        class CommonNeighbors(BaseFeature):
            ...
    """
    def decorator(cls):
        if name in _FEATURE_REGISTRY:
            logger.warning("特征 '%s' 已注册，将被覆盖。", name)
        _FEATURE_REGISTRY[name] = cls
        cls.feature_name = name
        return cls
    return decorator


def get_feature_class(name: str) -> type:
    if name not in _FEATURE_REGISTRY:
        raise KeyError(
            f"未找到特征 '{name}'，已注册特征：{list(_FEATURE_REGISTRY.keys())}"
        )
    return _FEATURE_REGISTRY[name]


def list_features() -> List[str]:
    return list(_FEATURE_REGISTRY.keys())


# ------------------------------------------------------------------ #
#  特征基类
# ------------------------------------------------------------------ #
class BaseFeature(abc.ABC):
    """链路预测特征基类。

    子类必须实现：
        - feature_dim  属性：返回该特征的维度（列数）
        - compute      方法：对给定的边对列表计算特征值

    Parameters
    ----------
    **params : 特征超参数，通过 self.params 访问。
    """
    feature_name: str = "base"

    def __init__(self, **params):
        self.params: Dict[str, Any] = params
        self._graph: Optional[nx.Graph] = None

    def bind_graph(self, G: nx.Graph) -> "BaseFeature":
        """绑定训练集图，返回 self 支持链式调用。"""
        self._graph = G
        self._on_graph_bound()
        return self

    def _on_graph_bound(self):
        """钩子：图绑定后的初始化（子类可选覆盖）。"""

    @property
    def graph(self) -> nx.Graph:
        if self._graph is None:
            raise RuntimeError("特征尚未绑定图，请先调用 bind_graph()。")
        return self._graph

    @property
    @abc.abstractmethod
    def feature_dim(self) -> int:
        """返回特征向量的维度（列数）。"""

    @abc.abstractmethod
    def compute(self, pairs: List[Tuple[Any, Any]], **kwargs) -> np.ndarray:
        """计算边对的特征矩阵。

        Parameters
        ----------
        pairs : list of (node1, node2)
        **kwargs : 额外上下文（如论文数据 DataFrame 等）

        Returns
        -------
        np.ndarray, shape (len(pairs), feature_dim)
        """

    def compute_dataframe(self, pairs: List[Tuple[Any, Any]], **kwargs) -> pd.DataFrame:
        arr = self.compute(pairs, **kwargs)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr, columns=self._column_names())

    def _column_names(self) -> List[str]:
        if self.feature_dim == 1:
            return [self.feature_name]
        return [f"{self.feature_name}_{i}" for i in range(self.feature_dim)]

    def __repr__(self):
        return f"{self.__class__.__name__}(params={self.params})"
