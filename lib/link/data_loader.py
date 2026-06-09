#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载器：读取 metadata.json 及对应的 CSV 文件。

metadata.json 实际结构（新版）：
{
  "generated_at": ...,
  "random_seed": 42,
  "neg_pos_ratio": 1.0,
  "test_strategy": "ratio_of_new",
  "n_test_sets": 30,
  "sample_ratio": 0.5,
  "datasets": {
    "train_2010_2018_test_2019": {
      "train_years": "2010-2018",
      "test_year": 2019,
      "train_nodes": 9616,
      "train_edges": 20593,
      "new_edges_total": 16036,
      "new_edges_qualified": 290,
      "new_edges_excluded": 15746,
      "train_positive": 20593,
      "train_negative": 20593,
      "train_total": 41186,
      "sample_set_num": 30,
      "positive_samples": 145,
      "negative_samples": 145,
      "total_samples": 290,
      "train_file": "train_2018.csv",
      "test_file_prefix": "test_2018_ratio_of_new",
      "test_file_naming": "test_2018_ratio_of_new_{0..29}.csv",
      "output_dir": "data/iiot/0410/train_2010_2018_test_2019"
    },
    ...
  }
}

文件结构（output_dir 下）：
  train_{year}.csv                    : node_u, node_v, label（训练集）
  test_{year}_{strategy}_{idx}.csv    : node_u, node_v, label（测试集，多集）
  test_{year}_{strategy}.csv          : node_u, node_v, label（测试集，单集）
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  单个数据集信息
# ------------------------------------------------------------------ #
class DatasetInfo:
    """封装单个时序切片的数据集信息。"""

    def __init__(self, dataset_id: str, meta: Dict[str, Any], base_dir: str):
        self.dataset_id: str = dataset_id

        # 从 train_years（如 "2010-2018"）解析年份
        train_years: str = meta["train_years"]
        parts = train_years.split("-")
        self.start_year:  int = int(parts[0])
        self.cutoff_year: int = int(parts[1])
        self.test_year:   int = meta["test_year"]

        # 目录（output_dir 可以是相对路径，相对于 base_dir）
        output_dir = meta["output_dir"]
        if os.path.isabs(output_dir):
            self.data_dir: str = output_dir
        else:
            self.data_dir: str = os.path.join(base_dir, output_dir)

        self.sample_set_num: int = meta["sample_set_num"]

        # ── 网络统计 ──
        self.train_nodes:  int = meta.get("train_nodes", -1)
        self.train_edges:  int = meta.get("train_edges", -1)
        self.train_density: float = meta.get("train_density", -1.0)

        # ── 新增边统计（旧版为 new_edges，新版拆分为三个字段）──
        # 兼容旧版：若新字段不存在则回退到 new_edges
        _new_edges_legacy = meta.get("new_edges", -1)
        self.new_edges_total:     int = meta.get("new_edges_total",     _new_edges_legacy)
        self.new_edges_qualified: int = meta.get("new_edges_qualified", _new_edges_legacy)
        self.new_edges_excluded:  int = meta.get("new_edges_excluded",  -1)

        # ── 训练集样本统计 ──
        self.train_positive: int = meta.get("train_positive", -1)
        self.train_negative: int = meta.get("train_negative", -1)
        self.train_total:    int = meta.get("train_total",    -1)

        # ── 测试集样本统计 ──
        self.positive_samples: int = meta.get("positive_samples", -1)
        self.negative_samples: int = meta.get("negative_samples", -1)
        self.total_samples:    int = meta.get("total_samples",    -1)

        # ── 文件名信息（新版提供，旧版兼容降级）──
        self.train_file: str = meta.get(
            "train_file",
            "train_samples.csv"          # 旧版默认文件名
        )
        self.test_file_prefix: str = meta.get(
            "test_file_prefix",
            "sample"                     # 旧版默认前缀
        )

    # ---- 路径属性 ------------------------------------------------- #

    @property
    def train_samples_path(self) -> str:
        """训练集 CSV 路径。"""
        return os.path.join(self.data_dir, self.train_file)

    @property
    def train_edges_path(self) -> str:
        return os.path.join(self.data_dir, "train_edges.csv")
    
    def test_sample_path(self, idx: int = 0) -> str:
        """
        测试集路径。

        文件名规则（与 pipeline.py 生成逻辑一致）：
          单个测试集 → {test_file_prefix}.csv
          多个测试集 → {test_file_prefix}_{idx}.csv
        """
        if idx < 0 or idx >= self.sample_set_num:
            raise IndexError(
                f"测试集索引 {idx} 超出范围 [0, {self.sample_set_num - 1}]"
            )
        if self.sample_set_num == 1:
            return os.path.join(self.data_dir, f"{self.test_file_prefix}.csv")
        return os.path.join(self.data_dir, f"{self.test_file_prefix}_{idx}.csv")

    # ---- 数据加载 ------------------------------------------------- #

    def load_train_samples(self) -> pd.DataFrame:
        """
        加载训练样本 DataFrame。
        列：node_u, node_v, label（新版）或 node1, node2, label（旧版）
        """
        df = pd.read_csv(self.train_samples_path)
        logger.info(
            "[%s] 训练样本: %d 条 (正=%d, 负=%d)",
            self.dataset_id, len(df),
            (df["label"] == 1).sum(), (df["label"] == 0).sum(),
        )
        return df


    def load_train_edges(self) -> pd.DataFrame:
        """加载训练图边 DataFrame，列：node1, node2, weight。"""
        df = pd.read_csv(self.train_edges_path)
        logger.info(
            "[%s] 训练图边: %d 条 (节点数≈%d)",
            self.dataset_id, len(df), self.train_nodes,
        )
        return df


    def load_test_samples(self, idx: int = 0) -> pd.DataFrame:
        """加载第 idx 个测试样本集。"""
        path = self.test_sample_path(idx)
        df = pd.read_csv(path)
        logger.debug("[%s] 测试样本[%d]: %d 条", self.dataset_id, idx, len(df))
        return df

    def load_all_test_samples(self) -> List[pd.DataFrame]:
        """加载全部 sample_set_num 个测试样本集。"""
        results = []
        for i in range(self.sample_set_num):
            results.append(self.load_test_samples(i))
        logger.info(
            "[%s] 已加载全部 %d 个测试集。", self.dataset_id, self.sample_set_num
        )
        return results

    # ---- 展示 ----------------------------------------------------- #

    def summary(self) -> str:
        return (
            f"DatasetInfo(\n"
            f"  id                  = {self.dataset_id}\n"
            f"  train_years         = {self.start_year}-{self.cutoff_year}\n"
            f"  test_year           = {self.test_year}\n"
            f"  train_nodes         = {self.train_nodes}\n"
            f"  train_edges         = {self.train_edges}\n"
            f"  train_density       = {self.train_density}\n"
            f"  new_edges_total     = {self.new_edges_total}\n"
            f"  new_edges_qualified = {self.new_edges_qualified}\n"
            f"  new_edges_excluded  = {self.new_edges_excluded}\n"
            f"  train_positive      = {self.train_positive}\n"
            f"  train_negative      = {self.train_negative}\n"
            f"  positive_samples    = {self.positive_samples}\n"
            f"  negative_samples    = {self.negative_samples}\n"
            f"  sample_set_num      = {self.sample_set_num}\n"
            f"  train_file          = {self.train_file}\n"
            f"  test_file_prefix    = {self.test_file_prefix}\n"
            f"  data_dir            = {self.data_dir}\n"
            f")"
        )

    def __repr__(self):
        return (
            f"DatasetInfo(id={self.dataset_id}, "
            f"cutoff={self.cutoff_year}, test={self.test_year}, "
            f"nodes={self.train_nodes}, edges={self.train_edges})"
        )


# ------------------------------------------------------------------ #
#  Metadata 加载器
# ------------------------------------------------------------------ #
class MetadataLoader:
    """从 metadata.json 加载所有时序数据集信息。

    Parameters
    ----------
    metadata_path : str
        metadata.json 文件路径。
    base_dir : str, optional
        数据根目录；若 output_dir 是相对路径，则相对于此目录。
        默认为 metadata.json 所在目录。

    Examples
    --------
    >>> loader = MetadataLoader("path/to/metadata.json")
    >>> for ds in loader:
    ...     print(ds)
    >>> ds = loader["train_2010_2018_test_2019"]
    >>> ds = loader.get_by_test_year(2019)
    """

    def __init__(self, metadata_path: str, base_dir: Optional[str] = None):
        self.metadata_path = str(metadata_path)
        self.base_dir = base_dir or str(Path(metadata_path).parent)
        self._raw: Dict[str, Any] = {}
        self._datasets: Dict[str, DatasetInfo] = {}
        self._load()

    def _load(self):
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self._raw = json.load(f)

        datasets_dict: Dict[str, Any] = self._raw.get("datasets", {})
        self._datasets = {
            ds_id: DatasetInfo(ds_id, ds_meta, self.base_dir)
            for ds_id, ds_meta in datasets_dict.items()
        }
        logger.info(
            "MetadataLoader: 加载了 %d 个数据集，时间范围 %s ~ %s。",
            len(self._datasets),
            min(ds.cutoff_year for ds in self._datasets.values()),
            max(ds.test_year   for ds in self._datasets.values()),
        )

    # ---- 全局参数 ------------------------------------------------- #

    @property
    def global_params(self) -> Dict[str, Any]:
        """
        全局参数（排除 datasets 字段）。

        新版字段：neg_pos_ratio, test_strategy, n_test_sets, sample_ratio 等
        旧版字段：negative_ratio, negative_strategy（已废弃）
        """
        return {k: v for k, v in self._raw.items() if k != "datasets"}

    @property
    def neg_pos_ratio(self) -> float:
        """负正样本比例（兼容新旧版字段名）。"""
        return self._raw.get("neg_pos_ratio",
               self._raw.get("negative_ratio", 1.0))

    @property
    def test_strategy(self) -> str:
        """测试集生成策略（兼容新旧版字段名）。"""
        return self._raw.get("test_strategy",
               self._raw.get("negative_strategy", "random"))

    @property
    def random_seed(self) -> int:
        return self._raw.get("random_seed", 42)

    @property
    def n_test_sets(self) -> int:
        return self._raw.get("n_test_sets", 1)

    @property
    def sample_ratio(self) -> float:
        return self._raw.get("sample_ratio", 1.0)

    # ---- 数据集访问 ----------------------------------------------- #

    @property
    def datasets(self) -> List[DatasetInfo]:
        """按 test_year 升序排列的数据集列表。"""
        return sorted(self._datasets.values(), key=lambda d: d.test_year)

    def __getitem__(self, dataset_id: str) -> DatasetInfo:
        if dataset_id not in self._datasets:
            raise KeyError(
                f"未找到数据集 '{dataset_id}'，"
                f"可用：{list(self._datasets.keys())}"
            )
        return self._datasets[dataset_id]

    def __len__(self) -> int:
        return len(self._datasets)

    def __iter__(self) -> Iterator[DatasetInfo]:
        return iter(self.datasets)

    def get_by_test_year(self, test_year: int) -> DatasetInfo:
        """按测试年份获取数据集。"""
        for ds in self._datasets.values():
            if ds.test_year == test_year:
                return ds
        raise KeyError(f"未找到 test_year={test_year} 的数据集。")

    def get_by_index(self, idx: int) -> DatasetInfo:
        """按顺序索引获取数据集（0=最早）。"""
        return self.datasets[idx]

    def summary(self) -> str:
        lines = ["=" * 72, "MetadataLoader 数据集概览", "=" * 72]
        for ds in self.datasets:
            lines.append(
                f"  [{ds.dataset_id}]\n"
                f"    train: {ds.start_year}-{ds.cutoff_year}  "
                f"test: {ds.test_year}  "
                f"nodes: {ds.train_nodes:,}  edges: {ds.train_edges:,}\n"
                f"    new_edges(qualified/total): "
                f"{ds.new_edges_qualified}/{ds.new_edges_total}  "
                f"test_samples: {ds.total_samples} × {ds.sample_set_num} sets"
            )
        lines.append("=" * 72)
        return "\n".join(lines)


# ------------------------------------------------------------------ #
#  论文数据加载器（不变）
# ------------------------------------------------------------------ #
class PaperDataLoader:
    """加载论文相关数据表，支持按年份过滤（防止数据泄露）。"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self._papers:       Optional[pd.DataFrame] = None
        self._paper_author: Optional[pd.DataFrame] = None
        self._paper_text:   Optional[pd.DataFrame] = None

    def load_papers(self) -> pd.DataFrame:
        if self._papers is None:
            path = os.path.join(self.data_dir, "papers.csv")
            self._papers = pd.read_csv(path)
            logger.info("papers.csv 加载完成 (%d 条)", len(self._papers))
        return self._papers

    def load_paper_author(self) -> pd.DataFrame:
        if self._paper_author is None:
            path = os.path.join(self.data_dir, "paper_author.csv")
            self._paper_author = pd.read_csv(path)
            logger.info("paper_author.csv 加载完成 (%d 条)", len(self._paper_author))
        return self._paper_author

    def load_paper_text(self) -> pd.DataFrame:
        if self._paper_text is None:
            path = os.path.join(self.data_dir, "paper_text.csv")
            self._paper_text = pd.read_csv(path)
            logger.info("paper_text.csv 加载完成 (%d 条)", len(self._paper_text))
        return self._paper_text

    def filter_by_year(self, cutoff_year: int) -> "PaperDataLoader":
        """返回截止到 cutoff_year（含）的论文数据副本，防止数据泄露。"""
        papers    = self.load_papers()
        valid_ids = set(papers.loc[papers["year"] <= cutoff_year, "paper_id"])

        filtered = PaperDataLoader.__new__(PaperDataLoader)
        filtered.data_dir = self.data_dir

        filtered._papers = (
            papers[papers["paper_id"].isin(valid_ids)].reset_index(drop=True)
        )
        pa = self.load_paper_author()
        filtered._paper_author = (
            pa[pa["paper_id"].isin(valid_ids)].reset_index(drop=True)
        )
        pt = self.load_paper_text()
        filtered._paper_text = (
            pt[pt["paper_id"].isin(valid_ids)].reset_index(drop=True)
        )

        logger.info(
            "filter_by_year(cutoff=%d): papers=%d, paper_author=%d, paper_text=%d",
            cutoff_year,
            len(filtered._papers),
            len(filtered._paper_author),
            len(filtered._paper_text),
        )
        return filtered
