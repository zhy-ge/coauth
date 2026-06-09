#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于网络结构的链路预测特征（局部 + 全局）

局部特征（适合大图，O(degree) 复杂度）：
  common_neighbors, jaccard_coefficient, adamic_adar,
  resource_allocation, preferential_attachment,
  salton_index, sorensen_index, hub_promoted, hub_depressed,
  lhn_index, node_degree_features

全局特征（需预计算全图矩阵，大图谨慎使用）：
  katz_similarity, local_path_index, svd_similarity
"""
from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp

from lib.link.feature_base import BaseFeature, register_feature

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  工具函数
# ------------------------------------------------------------------ #
def _safe_neighbors(G: nx.Graph, u) -> set:
    return set(G.neighbors(u)) if G.has_node(u) else set()

def _degree(G: nx.Graph, u) -> int:
    return G.degree(u) if G.has_node(u) else 0


# ================================================================== #
#  局部特征
# ================================================================== #

@register_feature("common_neighbors")
class CommonNeighbors(BaseFeature):
    """公共邻居数量。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = [len(_safe_neighbors(G, u) & _safe_neighbors(G, v)) for u, v in pairs]
        return np.array(res, dtype=np.float32).reshape(-1, 1)


# ================================================================== #
#  加权公共邻居（局部，无需预计算）
# ================================================================== #
'''
修改本特征算法
│  weighted_common_neighbors（4维）                               │
│      ├── wcn_sum   （加权公共邻居和）                            │
│      ├── wcn_min   （加权公共邻居最小值）                        │
│      ├── wcn_max   （加权公共邻居最大值）                        │
│      └── wcn_count ← 这就是 common_neighbors！                 │
│                                                                 │
│  因此后续加入的所有依赖 CN 的特征（jaccard, adamic_adar,         │
│  sorensen, salton, hub_promoted, hub_depressed, resource_       │
│  allocation）对随机森林来说都是冗余信息，AUC 不变。              │
│                                                                 │
│  只有 preferential_attachment 和 node_degree_features          │
│  提供了 wcn_count 之外的新信息（度数本身），才可能改变 AUC。 

@register_feature("weighted_common_neighbors")
class WeightedCommonNeighbors(BaseFeature):
    """加权公共邻居特征（4维）。

    对每个公共邻居 w，累加 w-u 和 w-v 边的权重，衍生出：
      wcn_sum   : sum( w(u,w) + w(v,w) )
      wcn_min   : sum( min(w(u,w), w(v,w)) )
      wcn_max   : sum( max(w(u,w), w(v,w)) )
      wcn_count : 公共邻居数量（无权版本）

    若图无权重，边权重默认为 1，此时 wcn_sum = 2 * wcn_count。
    """

    @property
    def feature_dim(self) -> int:
        return 4

    def _column_names(self):
        return ["wcn_sum", "wcn_min", "wcn_max", "wcn_count"]

    def compute(self, pairs, **kwargs) -> np.ndarray:
        G = self.graph
        weighted = nx.is_weighted(G)
        res = []
        for u, v in pairs:
            nu = _safe_neighbors(G, u)
            nv = _safe_neighbors(G, v)
            common = nu & nv
            wcn_sum = wcn_min_sum = wcn_max_sum = 0.0
            for w in common:
                if weighted:
                    w_uw = G[u][w].get("weight", 1.0) if G.has_edge(u, w) else 0.0
                    w_vw = G[v][w].get("weight", 1.0) if G.has_edge(v, w) else 0.0
                else:
                    w_uw = w_vw = 1.0
                wcn_sum     += w_uw + w_vw
                wcn_min_sum += min(w_uw, w_vw)
                wcn_max_sum += max(w_uw, w_vw)
            res.append([wcn_sum, wcn_min_sum, wcn_max_sum, float(len(common))])
        return np.array(res, dtype=np.float32)
'''
# 修改 link/feat_structural.py
@register_feature("weighted_common_neighbors")
class WeightedCommonNeighbors(BaseFeature):
    @property
    def feature_dim(self) -> int:
        return 1  # 改为1维，只返回加权和

    def compute(self, pairs, **kwargs) -> np.ndarray:
        G = self.graph
        weighted = nx.is_weighted(G)
        res = []
        for u, v in pairs:
            nu = _safe_neighbors(G, u)
            nv = _safe_neighbors(G, v)
            common = nu & nv
            score = 0.0
            for w in common:
                w_uw = G[u][w].get("weight", 1.0) if weighted else 1.0
                w_vw = G[v][w].get("weight", 1.0) if weighted else 1.0
                score += (w_uw + w_vw) / 2
            res.append(score)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("jaccard_coefficient")
class JaccardCoefficient(BaseFeature):
    """Jaccard 系数 = |N(u)∩N(v)| / |N(u)∪N(v)|。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            union = len(nu | nv)
            res.append(len(nu & nv) / union if union > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("adamic_adar")
class AdamicAdar(BaseFeature):
    """Adamic-Adar 指数 = Σ 1/log(|N(w)|) for w in N(u)∩N(v)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            common = _safe_neighbors(G, u) & _safe_neighbors(G, v)
            score = sum(1.0 / np.log(G.degree(w)) for w in common if G.degree(w) > 1)
            res.append(score)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("resource_allocation")
class ResourceAllocation(BaseFeature):
    """资源分配指数 = Σ 1/|N(w)| for w in N(u)∩N(v)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            common = _safe_neighbors(G, u) & _safe_neighbors(G, v)
            score = sum(1.0 / G.degree(w) for w in common if G.degree(w) > 0)
            res.append(score)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("preferential_attachment")
class PreferentialAttachment(BaseFeature):
    """优先连接 = |N(u)| * |N(v)|。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = [_degree(G, u) * _degree(G, v) for u, v in pairs]
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("salton_index")
class SaltonIndex(BaseFeature):
    """Salton 指数（余弦相似度）= |N(u)∩N(v)| / sqrt(|N(u)|*|N(v)|)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            denom = np.sqrt(len(nu) * len(nv))
            res.append(len(nu & nv) / denom if denom > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("sorensen_index")
class SorensenIndex(BaseFeature):
    """Sørensen 指数 = 2|N(u)∩N(v)| / (|N(u)|+|N(v)|)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            denom = len(nu) + len(nv)
            res.append(2 * len(nu & nv) / denom if denom > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("hub_promoted")
class HubPromoted(BaseFeature):
    """Hub Promoted = |N(u)∩N(v)| / min(|N(u)|,|N(v)|)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            denom = min(len(nu), len(nv))
            res.append(len(nu & nv) / denom if denom > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("hub_depressed")
class HubDepressed(BaseFeature):
    """Hub Depressed = |N(u)∩N(v)| / max(|N(u)|,|N(v)|)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            denom = max(len(nu), len(nv))
            res.append(len(nu & nv) / denom if denom > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("lhn_index")
class LHNIndex(BaseFeature):
    """LHN 指数 = |N(u)∩N(v)| / (|N(u)|*|N(v)|)。"""
    @property
    def feature_dim(self): return 1

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            nu, nv = _safe_neighbors(G, u), _safe_neighbors(G, v)
            denom = len(nu) * len(nv)
            res.append(len(nu & nv) / denom if denom > 0 else 0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)

'''
@register_feature("node_degree_features")
class NodeDegreeFeatures(BaseFeature):
    """节点度数特征：度u, 度v, 度差, 度积, 度和, 度最小, 度最大（共7维）。"""
    @property
    def feature_dim(self): return 7

    def _column_names(self):
        return ["degree_u", "degree_v", "degree_diff",
                "degree_product", "degree_sum", "degree_min", "degree_max"]

    def compute(self, pairs, **kwargs):
        G = self.graph
        res = []
        for u, v in pairs:
            du, dv = _degree(G, u), _degree(G, v)
            res.append([du, dv, abs(du-dv), du*dv, du+dv, min(du,dv), max(du,dv)])
        return np.array(res, dtype=np.float32)
'''

@register_feature("node_degree_features")
class NodeDegreeFeatures(BaseFeature):
    """节点度数相关特征。

    全部 7 个子特征：
      degree_u, degree_v, degree_diff,
      degree_product, degree_sum, degree_min, degree_max

    Parameters
    ----------
    selected : list of str, optional
        指定需要的子特征名称列表。
        默认为 None，表示使用全部 7 个特征。

    Examples
    --------
    # 使用全部 7 个特征
    >>> FeatureConfig("node_degree_features")

    # 只使用 degree_u, degree_v, degree_diff
    >>> FeatureConfig("node_degree_features", params={
    ...     "selected": ["degree_u", "degree_v", "degree_diff"]
    ... })

    # 只使用 degree_sum 和 degree_product（等价于 preferential_attachment）
    >>> FeatureConfig("node_degree_features", params={
    ...     "selected": ["degree_sum", "degree_product"]
    ... })
    """

    # 所有可选子特征的完整定义（顺序固定）
    _ALL_FEATURES = [
        "degree_u",
        "degree_v",
        "degree_diff",
        "degree_product",
        "degree_sum",
        "degree_min",
        "degree_max",
    ]

    def __init__(self, selected: list = None, **params):
        super().__init__(selected=selected, **params)

        if selected is None:
            # 默认使用全部
            self._selected = self._ALL_FEATURES.copy()
        else:
            # 校验传入的名称是否合法
            invalid = [s for s in selected if s not in self._ALL_FEATURES]
            if invalid:
                raise ValueError(
                    f"无效的子特征名称：{invalid}，"
                    f"可选：{self._ALL_FEATURES}"
                )
            self._selected = list(selected)

        # 记录每个选中特征在全量计算结果中的列索引
        self._selected_indices = [
            self._ALL_FEATURES.index(s) for s in self._selected
        ]

    @property
    def feature_dim(self) -> int:
        return len(self._selected)

    def _column_names(self):
        return self._selected.copy()

    def compute(self, pairs, **kwargs) -> np.ndarray:
        G = self.graph
        res = []
        for u, v in pairs:
            du = _degree(G, u)
            dv = _degree(G, v)
            # 始终计算全部 7 个值
            all_vals = [
                du,              # degree_u
                dv,              # degree_v
                abs(du - dv),    # degree_diff
                du * dv,         # degree_product
                du + dv,         # degree_sum
                min(du, dv),     # degree_min
                max(du, dv),     # degree_max
            ]
            # 只取选中的列
            res.append([all_vals[i] for i in self._selected_indices])
        return np.array(res, dtype=np.float32)

# ================================================================== #
#  全局特征（大图时谨慎使用，bind_graph 时预计算）
# ================================================================== #

@register_feature("katz_similarity")
class KatzSimilarity(BaseFeature):
    """Katz 相似度（稀疏矩阵近似）。

    Parameters
    ----------
    beta : float, default 0.005
        衰减因子，大图建议取更小值（如 0.001）。
    max_power : int, default 3
        最大路径长度。
    """
    def __init__(self, beta: float = 0.005, max_power: int = 3, **params):
        super().__init__(beta=beta, max_power=max_power, **params)
        self._katz_matrix = None
        self._node_index = None

    @property
    def feature_dim(self): return 1

    def _on_graph_bound(self):
        G = self.graph
        beta, max_power = self.params["beta"], self.params["max_power"]
        logger.info("KatzSimilarity: 预计算稀疏 Katz 矩阵 (nodes=%d)...", G.number_of_nodes())
        nodes = list(G.nodes())
        self._node_index = {n: i for i, n in enumerate(nodes)}
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float32)
        katz = sp.csr_matrix(A.shape, dtype=np.float32)
        Ak = A.copy()
        for k in range(1, max_power + 1):
            katz = katz + (beta ** k) * Ak
            if k < max_power:
                Ak = Ak.dot(A)
        self._katz_matrix = katz
        logger.info("KatzSimilarity: 预计算完成。")

    def compute(self, pairs, **kwargs):
        idx, K = self._node_index, self._katz_matrix
        res = []
        for u, v in pairs:
            if u in idx and v in idx:
                val = K[idx[u], idx[v]]
                res.append(float(val.toarray()[0,0]) if sp.issparse(val) else float(val))
            else:
                res.append(0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("local_path_index")
class LocalPathIndex(BaseFeature):
    """局部路径指数 LP = A² + ε·A³。

    Parameters
    ----------
    epsilon : float, default 0.001
    """
    def __init__(self, epsilon: float = 0.001, **params):
        super().__init__(epsilon=epsilon, **params)
        self._lp_matrix = None
        self._node_index = None

    @property
    def feature_dim(self): return 1

    def _on_graph_bound(self):
        G = self.graph
        epsilon = self.params["epsilon"]
        logger.info("LocalPathIndex: 预计算 LP 矩阵 (nodes=%d)...", G.number_of_nodes())
        nodes = list(G.nodes())
        self._node_index = {n: i for i, n in enumerate(nodes)}
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float32)
        A2 = A.dot(A)
        A3 = A2.dot(A)
        self._lp_matrix = A2 + epsilon * A3
        logger.info("LocalPathIndex: 预计算完成。")

    def compute(self, pairs, **kwargs):
        idx, LP = self._node_index, self._lp_matrix
        res = []
        for u, v in pairs:
            if u in idx and v in idx:
                val = LP[idx[u], idx[v]]
                res.append(float(val.toarray()[0,0]) if sp.issparse(val) else float(val))
            else:
                res.append(0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)


@register_feature("svd_similarity")
class SVDSimilarity(BaseFeature):
    """SVD 低秩近似相似度（节点嵌入内积）。

    Parameters
    ----------
    n_components : int, default 32
        保留的奇异值数量。
    """
    def __init__(self, n_components: int = 32, **params):
        super().__init__(n_components=n_components, **params)
        self._embeddings = None
        self._node_index = None

    @property
    def feature_dim(self): return 1

    def _on_graph_bound(self):
        from sklearn.utils.extmath import randomized_svd
        G = self.graph
        k = self.params["n_components"]
        logger.info("SVDSimilarity: 计算随机化 SVD (nodes=%d, k=%d)...", G.number_of_nodes(), k)
        nodes = list(G.nodes())
        self._node_index = {n: i for i, n in enumerate(nodes)}
        A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float32)
        k = min(k, min(A.shape) - 1)
        U, s, _ = randomized_svd(A, n_components=k, random_state=42)
        self._embeddings = U * np.sqrt(s)[np.newaxis, :]
        logger.info("SVDSimilarity: 完成。")

    def compute(self, pairs, **kwargs):
        idx, emb = self._node_index, self._embeddings
        res = []
        for u, v in pairs:
            if u in idx and v in idx:
                res.append(float(np.dot(emb[idx[u]], emb[idx[v]])))
            else:
                res.append(0.0)
        return np.array(res, dtype=np.float32).reshape(-1, 1)
