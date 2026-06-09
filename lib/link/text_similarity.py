#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于节点（作者）论文文本的相似性特征。

★ 防数据泄露设计 ★
─────────────────────────────────────────────────────────────────────
时间序列网络中，截止年份为 T 的训练集只能使用 year <= T 的论文数据。

保证机制（双重保险）：
  1. pipeline._bind_features() 调用 paper_data_loader.filter_by_year(cutoff_year)
     后再传入特征，确保传入的 paper_author_df / paper_text_df 已过滤。
  2. 本模块的 bind_graph() 接受可选的 cutoff_year 参数，若传入则在内部
     再次过滤，作为第二道防线。

正确的调用方式（由 pipeline 自动处理）：
  feat.bind_graph(
      G,
      papers_df=filtered_papers_df,        # 已过滤：year <= cutoff_year
      paper_author_df=filtered_pa_df,      # 已过滤
      paper_text_df=filtered_pt_df,        # 已过滤
      cutoff_year=2020,                    # 可选，用于内部二次校验
  )
─────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lib.link.feature_base import BaseFeature, register_feature

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  工具：构建作者文本语料
# ------------------------------------------------------------------ #
def _build_author_text(
    author_ids: List,
    paper_author_df: pd.DataFrame,
    paper_text_df: pd.DataFrame,
    text_fields: Tuple[str, ...] = ("title", "abstract"),
    cutoff_year: Optional[int] = None,
    papers_df: Optional[pd.DataFrame] = None,
) -> Dict[Any, str]:
    """为每个作者拼接其所有论文的文本。

    Parameters
    ----------
    author_ids      : 需要构建文本的作者 ID 列表
    paper_author_df : paper_id, author_id, author_order（应已按年份过滤）
    paper_text_df   : paper_id, title, abstract, keywords（应已按年份过滤）
    text_fields     : 使用的文本字段
    cutoff_year     : 若提供，则在内部再次过滤（需要 papers_df）
    papers_df       : paper_id, title, year（cutoff_year 过滤时需要）

    Returns
    -------
    dict: {author_id -> 拼接后的文本字符串}
    """
    # 二次过滤（防泄露第二道防线）
    if cutoff_year is not None and papers_df is not None:
        valid_ids = set(papers_df.loc[papers_df["year"] <= cutoff_year, "paper_id"])
        paper_author_df = paper_author_df[paper_author_df["paper_id"].isin(valid_ids)]
        paper_text_df = paper_text_df[paper_text_df["paper_id"].isin(valid_ids)]
        logger.debug(
            "_build_author_text: 二次过滤 cutoff=%d，有效论文=%d",
            cutoff_year, len(valid_ids),
        )

    # 只保留目标作者
    pa = paper_author_df[paper_author_df["author_id"].isin(set(author_ids))]

    # 合并文本字段
    text_cols = [c for c in text_fields if c in paper_text_df.columns]
    if not text_cols:
        logger.warning("_build_author_text: 指定的文本字段 %s 在 paper_text_df 中均不存在！", text_fields)
        return {}

    pt = paper_text_df[["paper_id"] + text_cols]
    merged = pa.merge(pt, on="paper_id", how="left")

    author_text: Dict[Any, str] = {}
    for aid, grp in merged.groupby("author_id"):
        parts = []
        for col in text_cols:
            if col in grp.columns:
                parts.extend(grp[col].dropna().astype(str).tolist())
        author_text[aid] = " ".join(parts)

    return author_text


# ================================================================== #
#  TF-IDF 余弦相似度
# ================================================================== #
@register_feature("tfidf_cosine_similarity")
class TFIDFCosineSimilarity(BaseFeature):
    """TF-IDF 文本余弦相似度特征（1维）。

    ★ 防泄露说明 ★
      TF-IDF 语料 = 截止到 cutoff_year 的论文文本（由 pipeline 传入已过滤数据）。
      测试集的节点若在训练图中不存在，相似度返回 0。

    Parameters
    ----------
    text_fields : tuple, default ("title", "abstract")
        使用的文本字段，可选 "title", "abstract", "keywords" 的任意组合。
    max_features : int, default 10000
        TF-IDF 词汇表大小。
    batch_size : int, default 2000
        分批计算，控制内存。

    bind_graph 额外参数（由 pipeline 传入）：
      papers_df       : pd.DataFrame  (paper_id, title, year)
      paper_author_df : pd.DataFrame  (paper_id, author_id, author_order) — 已按年过滤
      paper_text_df   : pd.DataFrame  (paper_id, title, abstract, keywords) — 已按年过滤
      cutoff_year     : int           — 用于内部二次校验
    """

    def __init__(
        self,
        text_fields: Tuple[str, ...] = ("title", "abstract"),
        max_features: int = 10000,
        batch_size: int = 2000,
        **params,
    ):
        super().__init__(
            text_fields=text_fields,
            max_features=max_features,
            batch_size=batch_size,
            **params,
        )
        self._tfidf_matrix = None
        self._node_index: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 1

    def bind_graph(self, G, **extra_data) -> "TFIDFCosineSimilarity":
        """覆盖 bind_graph，接受论文数据。"""
        self._graph = G
        self._on_graph_bound(**extra_data)
        return self

    def _on_graph_bound(self, **extra_data):
        papers_df = extra_data.get("papers_df")
        paper_author_df = extra_data.get("paper_author_df")
        paper_text_df = extra_data.get("paper_text_df")
        cutoff_year = extra_data.get("cutoff_year")

        if paper_author_df is None or paper_text_df is None:
            logger.warning(
                "TFIDFCosineSimilarity: 未提供论文数据，将返回零特征。\n"
                "  请在 bind_graph() 中传入 paper_author_df 和 paper_text_df。"
            )
            return

        G = self.graph
        nodes = list(G.nodes())
        self._node_index = {n: i for i, n in enumerate(nodes)}

        logger.info(
            "TFIDFCosineSimilarity: 构建作者文本语料 "
            "(authors=%d, cutoff_year=%s, fields=%s)...",
            len(nodes), cutoff_year, self.params["text_fields"],
        )

        author_text = _build_author_text(
            nodes,
            paper_author_df=paper_author_df,
            paper_text_df=paper_text_df,
            text_fields=self.params["text_fields"],
            cutoff_year=cutoff_year,
            papers_df=papers_df,
        )

        # 按节点顺序排列语料（无文本的节点用空字符串）
        corpus = [author_text.get(n, "") for n in nodes]
        empty_count = sum(1 for t in corpus if not t.strip())
        logger.info(
            "TFIDFCosineSimilarity: 语料构建完成，空文本节点=%d/%d",
            empty_count, len(nodes),
        )

        logger.info(
            "TFIDFCosineSimilarity: 拟合 TF-IDF (max_features=%d)...",
            self.params["max_features"],
        )
        vectorizer = TfidfVectorizer(
            max_features=self.params["max_features"],
            sublinear_tf=True,
            min_df=2,
        )
        self._tfidf_matrix = vectorizer.fit_transform(corpus)
        logger.info(
            "TFIDFCosineSimilarity: TF-IDF 矩阵形状 %s，非零元素=%d",
            self._tfidf_matrix.shape, self._tfidf_matrix.nnz,
        )

    def compute(self, pairs, **kwargs) -> np.ndarray:
        if self._tfidf_matrix is None or self._node_index is None:
            return np.zeros((len(pairs), 1), dtype=np.float32)

        idx = self._node_index
        mat = self._tfidf_matrix
        batch_size = self.params["batch_size"]
        result = np.zeros(len(pairs), dtype=np.float32)

        for start in range(0, len(pairs), batch_size):
            batch = pairs[start: start + batch_size]
            rows_u, rows_v, valid_pos = [], [], []
            for k, (u, v) in enumerate(batch):
                if u in idx and v in idx:
                    rows_u.append(idx[u])
                    rows_v.append(idx[v])
                    valid_pos.append(start + k)
            if rows_u:
                mat_u = mat[rows_u]
                mat_v = mat[rows_v]
                # 稀疏逐行点积
                dot = np.array(mat_u.multiply(mat_v).sum(axis=1)).flatten()
                norm_u = np.sqrt(np.array(mat_u.power(2).sum(axis=1)).flatten())
                norm_v = np.sqrt(np.array(mat_v.power(2).sum(axis=1)).flatten())
                denom = norm_u * norm_v
                sims = np.where(denom > 0, dot / denom, 0.0)
                for pos, sim in zip(valid_pos, sims):
                    result[pos] = float(sim)

        return result.reshape(-1, 1)


# ================================================================== #
#  论文数量特征
# ================================================================== #
@register_feature("paper_count_features")
class PaperCountFeatures(BaseFeature):
    """作者论文数量特征（5维）。

    ★ 防泄露说明 ★
      论文数量统计只使用截止到 cutoff_year 的论文（由 pipeline 传入已过滤数据）。

    特征：
      paper_count_u, paper_count_v : 两端作者论文数
      paper_count_diff             : 论文数差的绝对值
      paper_count_product          : 论文数之积
      paper_count_sum              : 论文数之和

    bind_graph 额外参数：
      paper_author_df : pd.DataFrame（已按年过滤）
    """

    def __init__(self, **params):
        super().__init__(**params)
        self._paper_counts: Optional[Dict] = None

    @property
    def feature_dim(self) -> int:
        return 5

    def _column_names(self):
        return [
            "paper_count_u", "paper_count_v",
            "paper_count_diff", "paper_count_product", "paper_count_sum",
        ]

    def bind_graph(self, G, **extra_data) -> "PaperCountFeatures":
        self._graph = G
        self._on_graph_bound(**extra_data)
        return self

    def _on_graph_bound(self, **extra_data):
        paper_author_df = extra_data.get("paper_author_df")
        cutoff_year = extra_data.get("cutoff_year")
        papers_df = extra_data.get("papers_df")

        if paper_author_df is None:
            logger.warning("PaperCountFeatures: 未提供 paper_author_df，将返回零特征。")
            return

        # 二次过滤保险
        pa = paper_author_df
        if cutoff_year is not None and papers_df is not None:
            valid_ids = set(papers_df.loc[papers_df["year"] <= cutoff_year, "paper_id"])
            pa = pa[pa["paper_id"].isin(valid_ids)]

        counts = pa.groupby("author_id")["paper_id"].nunique()
        self._paper_counts = counts.to_dict()
        logger.info(
            "PaperCountFeatures: 统计完成，有论文记录的作者数=%d，"
            "最大论文数=%d",
            len(self._paper_counts),
            max(self._paper_counts.values()) if self._paper_counts else 0,
        )

    def compute(self, pairs, **kwargs) -> np.ndarray:
        if self._paper_counts is None:
            return np.zeros((len(pairs), self.feature_dim), dtype=np.float32)
        pc = self._paper_counts
        res = []
        for u, v in pairs:
            cu = float(pc.get(u, 0))
            cv = float(pc.get(v, 0))
            res.append([cu, cv, abs(cu - cv), cu * cv, cu + cv])
        return np.array(res, dtype=np.float32)
