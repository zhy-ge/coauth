#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 15:38:14 2026
@author: gezhy

main.py
=======
合著网络链路预测工具 - 主调用入口。

使用方式：
    python main.py
或在 Jupyter Notebook 中直接调用 LinkPredictionPipeline。
"""

import logging
from lib.data.pipeline import LinkPredictionPipeline

# -----------------------------------------------------------------------
# 日志配置
# -----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# -----------------------------------------------------------------------
# 参数配置（按需修改）
# -----------------------------------------------------------------------
CONFIG = {
    # 数据文件目录（papers.csv / authors.csv / paper_author.csv 均在此）
    "data_dir":             "data/iiot/tables/",

    # 输出目录
    "output_dir":           "data/iiot/0414/",

    # 时间序列设置
    "start_year":           2010,
    "end_years":            list(range(2018, 2025)),

    # 正负样本比例（训练集和测试集共用）
    "neg_pos_ratio":        1.0,       # 1:1，可改为 2.0、3.0 等

    # 测试集策略（三选一）：
    #   "fixed_n"       → 每集固定 n_test_pos 条正样本
    #   "all_new_edges" → 全部候选新增边作为正样本（仅生成1个测试集）
    #   "ratio_of_new"  → 按 sample_ratio 比率抽取（推荐）
    "test_strategy":        "ratio_of_new",

    # fixed_n 策略：每个测试集的正样本数量
    "n_test_pos":           50,

    # ratio_of_new 策略：从候选正样本中抽取的比率
    "sample_ratio":         0.5,

    # 每个时间点生成的独立测试集数量
    # fixed_n / ratio_of_new 策略下设为 >1 可做统计显著性检验
    "n_test_sets":          30,

    # 数据清洗：过滤 GP 机构作者
    "filter_group_authors": True,

    # 随机种子
    "random_seed":          42,
}


# -----------------------------------------------------------------------
# 主函数
# -----------------------------------------------------------------------
def main():
    pipeline = LinkPredictionPipeline(**CONFIG)
    #pipeline.run(save_csv=False)
    pipeline.run(save_csv=True)

    # ---- 示例：获取 2020 年结果 ----
    train_2020  = pipeline.get_train_samples(2020)
    test_list   = pipeline.get_test_samples(2020)   # list，长度=n_test_sets
    G_2020      = pipeline.get_network(2020)

    print(f"\n[示例] 2020年训练集：{len(train_2020):,} 条样本")
    print(f"[示例] 2020年测试集：{len(test_list)} 个，首集 {len(test_list[0]):,} 条")
    print(f"[示例] 2020年网络：{G_2020.number_of_nodes():,} 节点，"
          f"{G_2020.number_of_edges():,} 边")

    # ---- 示例：切换策略对比 ----
    # pipeline2 = LinkPredictionPipeline(
    #     **{**CONFIG,
    #        "test_strategy": "fixed_n",
    #        "n_test_pos":    100,
    #        "n_test_sets":   30,
    #        "output_dir":    "./output_fixed_n",
    #     }
    # )
    # pipeline2.run()



if __name__ == "__main__":
    main()