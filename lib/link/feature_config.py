"""
FeatureConfig：特征配置项。

独立为单独文件，供 config.py 和 pipeline.py 共同导入，
避免两者之间的循环依赖。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from lib.link.feature_base import get_feature_class, BaseFeature


class FeatureConfig:
    """描述一个特征的配置项。

    Parameters
    ----------
    name : str
        注册的特征名称，如 "common_neighbors"。
        可用 list_features() 查看所有已注册特征。
    params : dict, optional
        特征超参数，不同特征有不同参数，见各特征类的文档注释。
    enabled : bool, default True
        是否启用该特征。False 时该特征会被 pipeline 跳过，
        方便做消融实验时快速开关某个特征。

    Examples
    --------
    >>> FeatureConfig("common_neighbors")
    >>> FeatureConfig("katz_similarity", params={"beta": 0.001, "max_power": 3})
    >>> FeatureConfig("pagerank_features", params={"alpha": 0.85, "tol": 1e-4})
    >>> FeatureConfig("tfidf_cosine_similarity", enabled=False)
    """

    def __init__(
        self,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
    ):
        self.name = name
        self.params: Dict[str, Any] = params or {}
        self.enabled = enabled

    def build(self) -> BaseFeature:
        """根据 name 和 params 实例化对应的特征对象。"""
        cls = get_feature_class(self.name)
        return cls(**self.params)

    def __repr__(self):
        status = "✓" if self.enabled else "✗"
        params_str = f", params={self.params}" if self.params else ""
        return f"FeatureConfig[{status}](name={self.name}{params_str})"
