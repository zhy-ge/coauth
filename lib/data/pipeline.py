#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pipeline.py
===========
流水线协调器：整合 DataLoader、NetworkBuilder、Sampler，
对外提供统一的高层接口，负责结果持久化（CSV + metadata.json）。
"""

import json
import pandas as pd
import networkx as nx
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Dict, Any
from tqdm import tqdm

from lib.data.data_loader import CoAuthorDataLoader
from lib.data.network_builder import TemporalNetworkBuilder
from lib.data.sample_generator import LinkPredictionSampler, TestStrategy


class LinkPredictionPipeline:
    """
    合著网络链路预测完整流水线。

    Parameters
    ----------
    data_dir : str
        数据文件目录（含 papers.csv / authors.csv / paper_author.csv）
    output_dir : str
        结果输出目录，默认 "./output"
    start_year : int
        网络累积起始年份，默认 2010
    end_years : list of int
        时间序列截止年份列表，默认 [2018..2024]
    neg_pos_ratio : float
        负正样本比例，默认 1.0
    test_strategy : str
        测试集生成策略："fixed_n" | "all_new_edges" | "ratio_of_new"
    n_test_pos : int
        【fixed_n 策略】每个测试集正样本数，默认 50
    sample_ratio : float
        【ratio_of_new 策略】正样本抽取比率，默认 0.5
    n_test_sets : int
        每个时间点生成的独立测试集数量，默认 1
    filter_group_authors : bool
        是否过滤机构作者，默认 True
    random_seed : int
        随机种子，默认 42
    """

    def __init__(
        self,
        data_dir: str = ".",
        output_dir: str = "./output",
        start_year: int = 2010,
        end_years: Optional[List[int]] = None,
        neg_pos_ratio: float = 1.0,
        test_strategy: TestStrategy = "ratio_of_new",
        n_test_pos: int = 50,
        sample_ratio: float = 0.5,
        n_test_sets: int = 1,
        filter_group_authors: bool = True,
        random_seed: int = 42,
    ):
        self.data_dir = str(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.end_years = end_years or list(range(2018, 2025))
        self.test_strategy = test_strategy
        self.n_test_sets = n_test_sets
        self.start_year = start_year

        self._config = {
            "data_dir":             str(data_dir),
            "output_dir":           str(output_dir),
            "start_year":           start_year,
            "end_years":            self.end_years,
            "neg_pos_ratio":        neg_pos_ratio,
            "test_strategy":        test_strategy,
            "n_test_pos":           n_test_pos,
            "sample_ratio":         sample_ratio,
            "n_test_sets":          n_test_sets,
            "filter_group_authors": filter_group_authors,
            "random_seed":          random_seed,
        }

        self.loader = CoAuthorDataLoader(
            data_dir=data_dir,
            filter_group_authors=filter_group_authors,
        )
        self.builder = TemporalNetworkBuilder(
            data_loader=self.loader,
            start_year=start_year,
            end_years=self.end_years,
        )
        self.sampler = LinkPredictionSampler(
            neg_pos_ratio=neg_pos_ratio,
            test_strategy=test_strategy,
            n_test_pos=n_test_pos,
            sample_ratio=sample_ratio,
            n_test_sets=n_test_sets,
            random_seed=random_seed,
        )

        self.train_samples: Dict[int, pd.DataFrame] = {}
        self.test_samples:  Dict[int, List[pd.DataFrame]] = {}

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def run(self, save_csv: bool = True) -> "LinkPredictionPipeline":
        """执行完整流水线。"""
        run_start = datetime.now(tz=timezone(timedelta(hours=8)))

        # ── Step 1 ──────────────────────────────────────────────────
        print("\n" + "=" * 60)
        print("STEP 1 / 4  加载数据")
        print("=" * 60)
        self.loader.load()

        # ── Step 2 ──────────────────────────────────────────────────
        all_years = sorted(set(self.end_years + [max(self.end_years) + 1]))
        self.builder.end_years = all_years

        print("\n" + "=" * 60)
        print("STEP 2 / 4  构建时间序列合著网络")
        print("=" * 60)
        self.builder.build_all()
        self.builder.print_summary()

        # ── Step 3 ──────────────────────────────────────────────────
        print("\n" + "=" * 60)
        print("STEP 3 / 4  自环检测报告")
        print("=" * 60)
        for year in self.end_years:
            self.builder.print_self_loop_details(year)

        # ── Step 4 ──────────────────────────────────────────────────
        print("\n" + "=" * 60)
        print(f"STEP 4 / 4  生成链路预测样本（测试策略：{self.test_strategy}）")
        print("=" * 60)

        datasets_meta: Dict[str, Any] = {}

        for end_year in tqdm(self.end_years, desc="生成样本（各时间点）"):
            print(f"\n[Pipeline] 处理截止年份：{end_year}")
            G_current = self.builder.get_network(end_year)
            G_future  = self.builder.get_network(end_year + 1)

            # 训练集
            train_df = self.sampler.generate_train_samples(G_current, end_year)
            self.train_samples[end_year] = train_df

            # 测试集
            test_list = self.sampler.generate_test_samples(
                G_current, G_future, end_year
            )
            self.test_samples[end_year] = test_list

            # 文件名规则
            train_filename = f"train_{end_year}.csv"
            test_prefix    = f"test_{end_year}_{self.test_strategy}"
            # 单个测试集时文件名无序号后缀，多个时加 _0, _1, ...
            test_filenames = [
                f"{test_prefix}.csv" if len(test_list) == 1
                else f"{test_prefix}_{idx}.csv"
                for idx in range(len(test_list))
            ]
            
            edges_df = pd.DataFrame(
                [(u, v, d['weight']) for u, v, d in G_current.edges(data=True)],
                columns=['node_u', 'node_v', 'weight']
            )
            nodes_df = pd.DataFrame({'node_id': list(G_current.nodes())})

            # 保存 CSV
            if save_csv:
                # 每个时间点单独建子目录
                sub_dir = (
                    self.output_dir
                    / f"train_{self.start_year}_{end_year}_test_{end_year + 1}"
                )
                sub_dir.mkdir(parents=True, exist_ok=True)
				
                edges_df.to_csv(sub_dir / 'train_edges.csv', index=False)
                nodes_df.to_csv(sub_dir / 'train_nodes.csv', index=False)
				
                train_df.to_csv(sub_dir / train_filename, index=False)
                for fname, test_df in zip(test_filenames, test_list):
                    test_df.to_csv(sub_dir / fname, index=False)

                print(
                    f"  [Pipeline] 已保存至 {sub_dir.name}："
                    f"训练集 1 个，测试集 {len(test_list)} 个"
                )

            # 收集元数据
            dataset_key = (
                f"train_{self.start_year}_{end_year}_test_{end_year + 1}"
            )
            datasets_meta[dataset_key] = self._build_dataset_meta(
                end_year=end_year,
                G_current=G_current,
                G_future=G_future,
                train_df=train_df,
                test_list=test_list,
                train_filename=train_filename,
                test_prefix=test_prefix,
                sub_dir_name=f"train_{self.start_year}_{end_year}_test_{end_year + 1}",
            )

        run_end = datetime.now(tz=timezone(timedelta(hours=8)))

        print("\n[Pipeline] ✅ 流水线执行完毕！")
        self.print_sample_summary()

        if save_csv:
            self._save_metadata(datasets_meta, run_start, run_end)

        return self

    # ------------------------------------------------------------------
    # 元数据：单个数据集条目（对标附件格式）
    # ------------------------------------------------------------------

    def _build_dataset_meta(
        self,
        end_year: int,
        G_current: nx.Graph,
        G_future: nx.Graph,
        train_df: pd.DataFrame,
        test_list: List[pd.DataFrame],
        train_filename: str,
        test_prefix: str,
        sub_dir_name: str,
    ) -> Dict[str, Any]:
        """构建单个时间点的元数据，格式对标 metadata.json 附件。"""

        # 候选正样本统计
        current_nodes    = set(G_current.nodes())
        current_edge_set = {(min(u,v), max(u,v)) for u,v in G_current.edges()}
        future_edge_set  = {(min(u,v), max(u,v)) for u,v in G_future.edges()}
        all_new_edges    = [e for e in future_edge_set if e not in current_edge_set]
        qualified_pos    = [
            e for e in all_new_edges
            if e[0] in current_nodes and e[1] in current_nodes
        ]

        # 训练集统计
        tr_pos = int((train_df["label"] == 1).sum()) if not train_df.empty else 0
        tr_neg = int((train_df["label"] == 0).sum()) if not train_df.empty else 0

        # 测试集统计（取首集代表，各集正负样本数相同）
        first_test = test_list[0] if test_list else pd.DataFrame()
        te_pos = int((first_test["label"] == 1).sum()) if not first_test.empty else 0
        te_neg = int((first_test["label"] == 0).sum()) if not first_test.empty else 0

        # 自环
        loops = self.builder.get_self_loop_report(end_year)

        return {
            # ── 时间范围 ──
            "train_years":          f"{self.start_year}-{end_year}",
            "test_year":            end_year + 1,

            # ── 训练网络统计 ──
            "train_nodes":          G_current.number_of_nodes(),
            "train_edges":          G_current.number_of_edges(),
            "train_density":        round(
                nx.density(G_current) if G_current.number_of_nodes() > 1 else 0.0, 8
            ),
            "self_loops_detected":  len(loops),

            # ── 新增边统计 ──
            "new_edges_total":      len(all_new_edges),
            "new_edges_qualified":  len(qualified_pos),
            "new_edges_excluded":   len(all_new_edges) - len(qualified_pos),

            # ── 训练集样本 ──
            "train_positive":       tr_pos,
            "train_negative":       tr_neg,
            "train_total":          tr_pos + tr_neg,

            # ── 测试集样本（每个测试集相同规模）──
            "sample_set_num":       len(test_list),
            "positive_samples":     te_pos,
            "negative_samples":     te_neg,
            "total_samples":        te_pos + te_neg,

            # ── 文件信息 ──
            "train_file":           train_filename,
            "test_file_prefix":     test_prefix,
            # 文件名规则说明：
            #   单个测试集 → {test_file_prefix}.csv
            #   多个测试集 → {test_file_prefix}_0.csv, _1.csv, ..., _{n-1}.csv
            "test_file_naming":     (
                f"{test_prefix}.csv"
                if len(test_list) == 1
                else f"{test_prefix}_{{0..{len(test_list)-1}}}.csv"
            ),
            "output_dir":           str(
                self.output_dir / sub_dir_name
            ),
        }

    # ------------------------------------------------------------------
    # 写入 metadata.json
    # ------------------------------------------------------------------

    def _save_metadata(
        self,
        datasets_meta: Dict[str, Any],
        run_start: datetime,
        run_end: datetime,
    ):
        """将元数据以附件风格写入 metadata.json。"""

        strategy_desc = {
            "fixed_n":       "从候选正样本中随机抽取固定数量，支持多次采样和统计显著性检验",
            "all_new_edges": "使用全部候选正样本，仅生成1个测试集",
            "ratio_of_new":  "按固定比率从候选正样本中抽取，兼顾均衡性和可重复采样",
        }

        metadata = {
            "generated_at":     run_start.isoformat(),
            "elapsed_seconds":  round((run_end - run_start).total_seconds(), 2),

            # ── 全局配置 ──
            "random_seed":      self._config["random_seed"],
            "start_year":       self._config["start_year"],
            "end_years":        self._config["end_years"],
            "neg_pos_ratio":    self._config["neg_pos_ratio"],
            "test_strategy":    self._config["test_strategy"],
            "test_strategy_description": strategy_desc.get(
                self.test_strategy, ""
            ),
            "n_test_sets":      self._config["n_test_sets"],
            "sample_ratio":     self._config["sample_ratio"],
            "n_test_pos":       self._config["n_test_pos"],
            "filter_group_authors": self._config["filter_group_authors"],

            # ── 原始数据统计 ──
            "source_data": {
                "n_papers":  len(self.loader.papers_df)
                             if self.loader.papers_df is not None else None,
                "n_authors": len(self.loader.authors_df)
                             if self.loader.authors_df is not None else None,
                "n_paper_author_records": len(self.loader.paper_author_df)
                             if self.loader.paper_author_df is not None else None,
                "year_range_min": int(self.loader.merged_df["year"].min())
                             if self.loader.merged_df is not None else None,
                "year_range_max": int(self.loader.merged_df["year"].max())
                             if self.loader.merged_df is not None else None,
            },

            # ── 各时间点数据集（对标附件 datasets 字段）──
            "datasets": datasets_meta,
        }

        meta_path = self.output_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"\n[Pipeline] 📄 元数据已保存：{meta_path}")
        print(f"[Pipeline] 总耗时：{metadata['elapsed_seconds']} 秒")

    # ------------------------------------------------------------------
    # 结果查询接口
    # ------------------------------------------------------------------


    def get_train_samples(self, end_year: int) -> pd.DataFrame:
        return self.train_samples.get(end_year, pd.DataFrame())

    def get_test_samples(self, end_year: int) -> List[pd.DataFrame]:
        return self.test_samples.get(end_year, [])

    def get_network(self, end_year: int) -> nx.Graph:
        return self.builder.get_network(end_year)

    def print_sample_summary(self):
        print("\n" + "=" * 78)
        print(
            f"  {'截止年份':^8} {'训练正':^10} {'训练负':^10} "
            f"{'测试集数':^8} {'测试正(首集)':^14} {'测试负(首集)':^14}"
        )
        print("=" * 78)
        for year in sorted(self.end_years):
            tr      = self.train_samples.get(year, pd.DataFrame())
            te_list = self.test_samples.get(year, [])
            te      = te_list[0] if te_list else pd.DataFrame()
            tr_pos  = int((tr["label"] == 1).sum()) if not tr.empty else 0
            tr_neg  = int((tr["label"] == 0).sum()) if not tr.empty else 0
            te_pos  = int((te["label"] == 1).sum()) if not te.empty else 0
            te_neg  = int((te["label"] == 0).sum()) if not te.empty else 0
            print(
                f"  {year:^8} {tr_pos:^10,} {tr_neg:^10,} "
                f"{len(te_list):^8} {te_pos:^14,} {te_neg:^14,}"
            )
        print("=" * 78)
