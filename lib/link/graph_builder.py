#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从边列表构建 NetworkX 图。
"""
from __future__ import annotations
import logging
from typing import Optional

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)


class GraphBuilder:
    """从 train_edges.csv 构建 NetworkX 无向图。

    Parameters
    ----------
    weighted : bool, default True
        是否使用边权重。
    """

    def __init__(self, weighted: bool = True):
        self.weighted = weighted

    def build(self, edges_df: pd.DataFrame) -> nx.Graph:
        """从边 DataFrame 构建图。

        Parameters
        ----------
        edges_df : DataFrame with columns [node_u, node_v, weight(optional)]

        Returns
        -------
        nx.Graph
        """
        G = nx.Graph()

        if self.weighted and "weight" in edges_df.columns:
            edges = [
                (row["node_u"], row["node_v"], {"weight": row["weight"]})
                for _, row in edges_df.iterrows()
            ]
        else:
            edges = [
                (row["node_u"], row["node_v"])
                for _, row in edges_df.iterrows()
            ]

        G.add_edges_from(edges)
        logger.info(
            "GraphBuilder: 构建图完成 (nodes=%d, edges=%d)",
            G.number_of_nodes(), G.number_of_edges()
        )
        return G

    def build_fast(self, edges_df: pd.DataFrame) -> nx.Graph:
        """使用 from_pandas_edgelist 快速构建（大图推荐）。"""
        if self.weighted and "weight" in edges_df.columns:
            G = nx.from_pandas_edgelist(
                edges_df, "node_u", "node_v",
                edge_attr="weight",
                create_using=nx.Graph(),
            )
        else:
            G = nx.from_pandas_edgelist(
                edges_df, "node_u", "node_v",
                create_using=nx.Graph(),
            )
        logger.info(
            "GraphBuilder: 快速构建图完成 (nodes=%d, edges=%d)",
            G.number_of_nodes(), G.number_of_edges()
        )
        return G
