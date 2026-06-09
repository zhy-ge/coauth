#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验配置管理：支持从 YAML/JSON 文件加载，也可直接代码构建。
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from lib.link.feature_config import FeatureConfig

FeatureConfigEntry = FeatureConfig
logger = logging.getLogger(__name__)

'''
@dataclass
class FeatureConfigEntry:
    """单个特征的配置条目。"""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
'''

@dataclass
class ExperimentConfig:
    """完整实验配置。

    Attributes
    ----------
    experiment_name : str
        实验名称（用于结果目录命名）。
    metadata_path : str
        metadata.json 路径。
    paper_data_dir : str or None
        论文数据目录（papers.csv 等所在目录）。
    features : list of FeatureConfigEntry
        特征配置列表。
    model_name : str
        模型名称。
    model_params : dict
        模型超参数。
    calibrate_threshold : bool
        是否自适应校准阈值。
    threshold_metric : str
        阈值校准指标。
    val_ratio : float
        验证集比例。
    output_dir : str
        结果输出目录。
    batch_size : int
        特征提取批大小。
    dataset_ids : list or None
        指定运行的数据集 ID 列表，None 表示全部运行。
    """
    experiment_name: str = "link_prediction_exp"
    metadata_path: str = "data/iiot/20260406/metadata.json" # "metadata.json"
    paper_data_dir: Optional[str] = "data/iiot/tables/" # None paper_text.csv

    features: List[FeatureConfigEntry] = field(default_factory=lambda: [
        FeatureConfigEntry("weighted_common_neighbors"),
        FeatureConfigEntry("jaccard_coefficient"),
        FeatureConfigEntry("adamic_adar"),
        FeatureConfigEntry("resource_allocation"),
        FeatureConfigEntry("preferential_attachment"),
        FeatureConfigEntry("salton_index"),
        FeatureConfigEntry("sorensen_index"),
        FeatureConfigEntry("hub_promoted"),
        FeatureConfigEntry("hub_depressed"),
        FeatureConfigEntry("lhn_index"),
        FeatureConfigEntry("node_degree_features", params={
            "selected": ["degree_u", "degree_v", "degree_diff"]}),
        # ---------- 文本特征（需要 paper_data_dir）----------
        FeatureConfigEntry(
            "tfidf_cosine_similarity",
            params={"text_fields": ("title", "abstract"), "max_features": 10000},
            enabled=True,   # ← 有论文数据时改为 True
        ),
    ])

    model_name: str = "lightgbm"
    model_params: Dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "n_jobs": -1,
    })

    calibrate_threshold: bool = True
    threshold_metric: str = "f1"
    val_ratio: float = 0.15

    output_dir: str = "output"
    batch_size: int = 5000

    dataset_ids: Optional[List[str]] = None   # None = 全部

    # ---------------------------------------------------------------- #
    #  序列化 / 反序列化
    # ---------------------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "metadata_path": self.metadata_path,
            "paper_data_dir": self.paper_data_dir,
            "features": [
                {"name": f.name, "params": f.params, "enabled": f.enabled}
                for f in self.features
            ],
            "model_name": self.model_name,
            "model_params": self.model_params,
            "calibrate_threshold": self.calibrate_threshold,
            "threshold_metric": self.threshold_metric,
            "val_ratio": self.val_ratio,
            "output_dir": self.output_dir,
            "batch_size": self.batch_size,
            "dataset_ids": self.dataset_ids,
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info("配置已保存：%s", path)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        cfg = cls()
        for k, v in d.items():
            if k == "features":
                cfg.features = [
                    FeatureConfigEntry(
                        name=f["name"],
                        params=f.get("params", {}),
                        enabled=f.get("enabled", True),
                    )
                    for f in v
                ]
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: str) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        logger.info("配置已从 %s 加载", path)
        return cls.from_dict(d)

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        try:
            import yaml
        except ImportError:
            raise ImportError("请安装 pyyaml：pip install pyyaml")
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        logger.info("配置已从 %s 加载", path)
        return cls.from_dict(d)

    def print_summary(self):
        print("\n" + "=" * 60)
        print(f"实验配置：{self.experiment_name}")
        print("=" * 60)
        print(f"  metadata_path   : {self.metadata_path}")
        print(f"  paper_data_dir  : {self.paper_data_dir}")
        print(f"  model           : {self.model_name}")
        print(f"  model_params    : {self.model_params}")
        print(f"  calibrate_thresh: {self.calibrate_threshold} ({self.threshold_metric})")
        print(f"  val_ratio       : {self.val_ratio}")
        print(f"  output_dir      : {self.output_dir}")
        print(f"  batch_size      : {self.batch_size}")
        print(f"  features ({len(self.features)}):")
        for f in self.features:
            status = "✓" if f.enabled else "✗"
            print(f"    [{status}] {f.name}  {f.params}")
        print("=" * 60 + "\n")
