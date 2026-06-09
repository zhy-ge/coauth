#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""特征诊断脚本"""

import numpy as np
import networkx as nx
from lib.link.feature_base import get_feature_class

def diagnose_features(G: nx.Graph, n_sample_pairs: int = 1000):
    """诊断图 G 的特征统计信息"""
    
    nodes = list(G.nodes())
    if len(nodes) < 2:
        print("节点数不足")
        return
    
    rng = np.random.RandomState(42)
    pairs = []
    for _ in range(n_sample_pairs):
        u = rng.choice(nodes)
        v = rng.choice(nodes)
        if u != v:
            pairs.append((u, v))
    
    feature_configs = [
        ("common_neighbors", {}),
        ("weighted_common_neighbors", {}),
        ("jaccard_coefficient", {}),
        ("adamic_adar", {}),
        ("resource_allocation", {}),
        ("salton_index", {}),
        ("sorensen_index", {}),
        ("hub_promoted", {}),
        ("hub_depressed", {}),
        ("lhn_index", {}),
        ("preferential_attachment", {}),
        ("node_degree_features", {"selected": ["degree_u", "degree_v", "degree_diff"]}),
        ("katz_similarity", {}),
        ("local_path_index", {}),
        ("svd_similarity", {}),
        ("pagerank_features", {}),
        ("clustering_coefficient", {}),
        ("local_clustering_avg", {}),
        ("core_number_features", {}),
        ("neighbor_overlap", {}),
    ]
    
    print(f"\n{'='*70}")
    print(f"节点数: {len(nodes):,}, 边数: {G.number_of_edges():,}")
    print(f"采样节点对数: {len(pairs):,}")
    print(f"{'='*70}")
    print(f"{'特征名称':<30} {'非零比例':>12} {'均值':>12} {'标准差':>12} {'维度':>6}")
    print(f"{'-'*70}")
    
    for name, params in feature_configs:
        try:
            feature = get_feature_class(name)(**params).bind_graph(G)
            values = feature.compute(pairs)
            
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            
            flat_vals = values.flatten()
            non_zero_ratio = (flat_vals != 0).mean()
            mean_val = flat_vals.mean()
            std_val = flat_vals.std()
            
            print(f"{name:<30} {non_zero_ratio:>12.4f} {mean_val:>12.6f} {std_val:>12.6f} {values.shape[1]:>6}")
        except Exception as e:
            print(f"{name:<30} {'ERROR':>12} - {str(e)[:30]}")
    
    print(f"{'='*70}\n")

# 使用示例
if __name__ == "__main__":
    # 加载你的网络
    from lib.data.data_loader import CoAuthorDataLoader
    from lib.data.network_builder import TemporalNetworkBuilder
    
    loader = CoAuthorDataLoader(data_dir=".", filter_group_authors=True)
    loader.load()
    
    builder = TemporalNetworkBuilder(data_loader=loader, start_year=2010, end_years=[2018, 2019, 2020, 2021, 2022, 2023, 2024])
    builder.build_all()
    
    # 诊断不同年份的网络
    for year in [2018, 2020, 2022, 2024]:
        G = builder.get_network(year)
        print(f"\n{'='*70}")
        print(f"诊断年份: {year}")
        diagnose_features(G, n_sample_pairs=5000)

