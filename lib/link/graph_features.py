"""
图级别补充特征（需要全图遍历，bind_graph 时预计算缓存）。

已注册特征：
  weighted_common_neighbors   加权公共邻居（4维）
  clustering_coefficient      节点聚类系数特征（6维）
  local_clustering_avg        两端节点及公共邻居的平均聚类系数（3维）
  core_number_features        k-core 核心数特征（5维）
  pagerank_features           PageRank 特征（6维）
  neighbor_overlap            邻居重叠度特征（3维）
  weighted_degree_features    加权度数特征（8维）

注意：
  - 预计算在 bind_graph 时完成并缓存，compute 时只做字典查询，速度快。
  - 对于 7 万节点的大图：
      clustering_coefficient / local_clustering_avg : ~10-30 秒
      core_number_features                          : ~5-10 秒
      pagerank_features                             : ~10-30 秒（可调 max_iter/tol）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from lib.link.feature_base import BaseFeature, register_feature

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  工具函数
# ------------------------------------------------------------------ #
def _safe_get(d: Optional[Dict], key, default: float = 0.0) -> float:
    """安全从字典取值，节点不存在时返回 default。"""
    if d is None:
        return default
    return float(d.get(key, default))


def _safe_neighbors(G: nx.Graph, u) -> set:
    return set(G.neighbors(u)) if G.has_node(u) else set()


# ================================================================== #
#  聚类系数特征（全图预计算）
# ================================================================== #
@register_feature("clustering_coefficient")
class ClusteringCoefficientFeature(BaseFeature):
    """节点聚类系数特征（6维）。

    预计算全图聚类系数，compute 时查表。

    特征：
      cc_u       : 节点 u 的聚类系数
      cc_v       : 节点 v 的聚类系数
      cc_avg     : (cc_u + cc_v) / 2
      cc_diff    : |cc_u - cc_v|
      cc_product : cc_u * cc_v
      cc_max     : max(cc_u, cc_v)
    """

    def __init__(self, **params):
        super().__init__(**params)
        self._cc: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 6

    def _column_names(self):
        return ["cc_u", "cc_v", "cc_avg", "cc_diff", "cc_product", "cc_max"]

    def _on_graph_bound(self):
        G = self.graph
        logger.info(
            "ClusteringCoefficientFeature: 计算全图聚类系数 (nodes=%d)...",
            G.number_of_nodes(),
        )
        self._cc = nx.clustering(G)
        logger.info("ClusteringCoefficientFeature: 完成。")

    def compute(self, pairs, **kwargs) -> np.ndarray:
        cc = self._cc
        res = []
        for u, v in pairs:
            cu = _safe_get(cc, u)
            cv = _safe_get(cc, v)
            res.append([
                cu, cv,
                (cu + cv) / 2.0,
                abs(cu - cv),
                cu * cv,
                max(cu, cv),
            ])
        return np.array(res, dtype=np.float32)


# ================================================================== #
#  局部聚类均值（全图预计算）
# ================================================================== #
@register_feature("local_clustering_avg")
class LocalClusteringAvg(BaseFeature):
    """两端节点及其公共邻居的平均聚类系数（3维）。

    预计算全图聚类系数，compute 时查表并计算公共邻居均值。

    特征：
      lca_uv_avg     : (cc_u + cc_v) / 2
      lca_common_avg : 公共邻居的平均聚类系数（无公共邻居时为 0）
      lca_all_avg    : u、v 及所有公共邻居的整体平均聚类系数
    """

    def __init__(self, **params):
        super().__init__(**params)
        self._cc: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 3

    def _column_names(self):
        return ["lca_uv_avg", "lca_common_avg", "lca_all_avg"]

    def _on_graph_bound(self):
        G = self.graph
        logger.info(
            "LocalClusteringAvg: 计算全图聚类系数 (nodes=%d)...",
            G.number_of_nodes(),
        )
        self._cc = nx.clustering(G)
        logger.info("LocalClusteringAvg: 完成。")

    def compute(self, pairs, **kwargs) -> np.ndarray:
        cc = self._cc
        G = self.graph
        res = []
        for u, v in pairs:
            cu = _safe_get(cc, u)
            cv = _safe_get(cc, v)
            uv_avg = (cu + cv) / 2.0

            common = _safe_neighbors(G, u) & _safe_neighbors(G, v)
            if common:
                common_cc_vals = [_safe_get(cc, w) for w in common]
                common_avg = float(np.mean(common_cc_vals))
                all_avg = float(np.mean([cu, cv] + common_cc_vals))
            else:
                common_avg = 0.0
                all_avg = uv_avg

            res.append([uv_avg, common_avg, all_avg])
        return np.array(res, dtype=np.float32)


# ================================================================== #
#  k-core 核心数特征（全图预计算）
# ================================================================== #
@register_feature("core_number_features")
class CoreNumberFeatures(BaseFeature):
    """k-core 核心数特征（5维）。

    预计算全图 k-core 分解。

    特征：
      core_u       : 节点 u 的核心数
      core_v       : 节点 v 的核心数
      core_sum     : core_u + core_v
      core_product : core_u * core_v
      core_min     : min(core_u, core_v)
    """

    def __init__(self, **params):
        super().__init__(**params)
        self._core: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 5

    def _column_names(self):
        return ["core_u", "core_v", "core_sum", "core_product", "core_min"]

    def _on_graph_bound(self):
        G = self.graph
        logger.info(
            "CoreNumberFeatures: 计算 k-core 分解 (nodes=%d)...",
            G.number_of_nodes(),
        )
        self._core = nx.core_number(G)
        logger.info("CoreNumberFeatures: 完成。")

    def compute(self, pairs, **kwargs) -> np.ndarray:
        core = self._core
        res = []
        for u, v in pairs:
            cu = _safe_get(core, u)
            cv = _safe_get(core, v)
            res.append([cu, cv, cu + cv, cu * cv, min(cu, cv)])
        return np.array(res, dtype=np.float32)


# ================================================================== #
#  PageRank 特征（全图预计算）
# ================================================================== #
@register_feature("pagerank_features")
class PageRankFeatures(BaseFeature):
    """PageRank 特征（6维）。

    预计算全图 PageRank，compute 时查表。

    Parameters
    ----------
    alpha : float, default 0.85
        阻尼系数。
    max_iter : int, default 100
        最大迭代次数（大图可适当减小）。
    tol : float, default 1e-6
        收敛容差（大图可适当放大，如 1e-4）。

    特征：
      pr_u       : 节点 u 的 PageRank
      pr_v       : 节点 v 的 PageRank
      pr_sum     : pr_u + pr_v
      pr_product : pr_u * pr_v
      pr_diff    : |pr_u - pr_v|
      pr_max     : max(pr_u, pr_v)
    """

    def __init__(
        self,
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        **params,
    ):
        super().__init__(alpha=alpha, max_iter=max_iter, tol=tol, **params)
        self._pr: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 6

    def _column_names(self):
        return ["pr_u", "pr_v", "pr_sum", "pr_product", "pr_diff", "pr_max"]

    def _on_graph_bound(self):
        G = self.graph
        logger.info(
            "PageRankFeatures: 计算 PageRank (nodes=%d, alpha=%.2f, max_iter=%d)...",
            G.number_of_nodes(),
            self.params["alpha"],
            self.params["max_iter"],
        )
        self._pr = nx.pagerank(
            G,
            alpha=self.params["alpha"],
            max_iter=self.params["max_iter"],
            tol=self.params["tol"],
        )
        logger.info("PageRankFeatures: 完成。")

    def compute(self, pairs, **kwargs) -> np.ndarray:
        pr = self._pr
        res = []
        for u, v in pairs:
            pu = _safe_get(pr, u)
            pv = _safe_get(pr, v)
            res.append([pu, pv, pu + pv, pu * pv, abs(pu - pv), max(pu, pv)])
        return np.array(res, dtype=np.float32)


# ================================================================== #
#  邻居重叠度特征（局部，无需预计算）
# ================================================================== #
@register_feature("neighbor_overlap")
class NeighborOverlap(BaseFeature):
    """邻居重叠度特征（3维）。

    特征：
      overlap_ratio_u   : |N(u)∩N(v)| / |N(u)|（从 u 视角看的重叠比例）
      overlap_ratio_v   : |N(u)∩N(v)| / |N(v)|（从 v 视角看的重叠比例）
      overlap_ratio_avg : (overlap_ratio_u + overlap_ratio_v) / 2
    """

    @property
    def feature_dim(self) -> int:
        return 3

    def _column_names(self):
        return ["overlap_ratio_u", "overlap_ratio_v", "overlap_ratio_avg"]

    def compute(self, pairs, **kwargs) -> np.ndarray:
        G = self.graph
        res = []
        for u, v in pairs:
            nu = _safe_neighbors(G, u)
            nv = _safe_neighbors(G, v)
            inter = len(nu & nv)
            r_u = inter / len(nu) if nu else 0.0
            r_v = inter / len(nv) if nv else 0.0
            res.append([r_u, r_v, (r_u + r_v) / 2.0])
        return np.array(res, dtype=np.float32)


# ================================================================== #
#  加权度数特征（全图预计算）
# ================================================================== #
@register_feature("weighted_degree_features")
class WeightedDegreeFeatures(BaseFeature):
    """加权度数特征（8维）。

    预计算全图加权度，compute 时查表。

    特征：
      wdeg_u       : 节点 u 的加权度（边权重之和）
      wdeg_v       : 节点 v 的加权度
      wdeg_sum     : wdeg_u + wdeg_v
      wdeg_diff    : |wdeg_u - wdeg_v|
      wdeg_product : wdeg_u * wdeg_v
      wdeg_ratio   : min(wdeg_u, wdeg_v) / max(wdeg_u, wdeg_v)
      deg_u        : 节点 u 的无权度数
      deg_v        : 节点 v 的无权度数

    若图无权重，加权度退化为普通度数。
    """

    def __init__(self, **params):
        super().__init__(**params)
        self._wdeg: Optional[Dict] = None
        self._deg:  Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 8

    def _column_names(self):
        return [
            "wdeg_u", "wdeg_v", "wdeg_sum", "wdeg_diff",
            "wdeg_product", "wdeg_ratio", "deg_u", "deg_v",
        ]

    def _on_graph_bound(self):
        G = self.graph
        logger.info(
            "WeightedDegreeFeatures: 计算加权度 (nodes=%d, weighted=%s)...",
            G.number_of_nodes(), nx.is_weighted(G),
        )
        if nx.is_weighted(G):
            self._wdeg = dict(G.degree(weight="weight"))
        else:
            self._wdeg = dict(G.degree())
        self._deg = dict(G.degree())
        logger.info("WeightedDegreeFeatures: 完成。")

    def compute(self, pairs, **kwargs) -> np.ndarray:
        wdeg = self._wdeg
        deg  = self._deg
        res = []
        for u, v in pairs:
            wu = _safe_get(wdeg, u)
            wv = _safe_get(wdeg, v)
            du = _safe_get(deg, u)
            dv = _safe_get(deg, v)
            ratio = min(wu, wv) / max(wu, wv) if max(wu, wv) > 0 else 0.0
            res.append([wu, wv, wu + wv, abs(wu - wv), wu * wv, ratio, du, dv])
        return np.array(res, dtype=np.float32)
